"""Ranking-based fine-tuning trainer for ProFam.

Following the approach of Hawkins-Hooker et al.: compute frozen MSA context
embeddings (KV cache) ONCE with a frozen copy of the model, then fine-tune
only the decoder mapping from frozen context to sequence likelihoods.
"""

import copy
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from ranking_ft.losses.bradley_terry import bradley_terry_loss
from ranking_ft.scoring.differentiable_scorer import (
    build_prompt_ids,
    cache_context,
    score_variants_differentiable,
    score_variants_no_grad,
)


class RankingFinetuner:
    """Fine-tune ProFam with Bradley-Terry ranking loss on ProteinGym data."""

    def __init__(
        self,
        model,
        tokenized_conditioning_sequences,
        config,
        weights=None,
    ):
        self.model = model
        self.tokenized_conditioning_sequences = tokenized_conditioning_sequences
        self.config = config
        self.weights = weights
        self.device = getattr(config, "device", "cuda")
        self.dtype = getattr(config, "dtype", "bfloat16")
        self.best_state_dict = None

    def _tokenize_variants(self, sequences):
        comp_tok = self.model.tokenizer.encode_completions(
            sequences,
            bos_token=self.model.tokenizer.sep_token,
            eos_token=self.model.tokenizer.sep_token,
        )
        completion_ids = (
            torch.as_tensor(comp_tok["input_ids"], dtype=torch.long)
            .unsqueeze(0)
            .to(self.device)
        )
        return completion_ids

    def _build_prompt_ids(self, seed=None):
        """Build MSA prompt token IDs."""
        rng = np.random.default_rng(seed)
        return build_prompt_ids(
            self.tokenized_conditioning_sequences,
            sep_token_id=self.model.tokenizer.sep_token_id,
            start_tokens=getattr(self.config, "start_tokens", [47, 63]),
            max_context_tokens=getattr(self.config, "max_context_tokens", 8000),
            weights=self.weights,
            rng=rng,
        )

    def _compute_frozen_kv_cache(self, prompt_ids):
        """Compute KV cache using a frozen copy of the model.

        Creates a temporary frozen copy, computes the cache, then deletes the copy
        to free GPU memory. The cache is detached and will remain fixed during training.
        """
        print("  Computing frozen KV cache with encoder copy...")
        # Create frozen encoder copy
        frozen_model = copy.deepcopy(self.model)
        frozen_model.eval()
        for p in frozen_model.parameters():
            p.requires_grad = False

        # Compute KV cache
        past_kv = cache_context(frozen_model, prompt_ids, self.device)

        # Detach all tensors in the cache to ensure no grad graph links to frozen model
        detached_kv = tuple(
            tuple(t.detach().clone() for t in layer_kv)
            for layer_kv in past_kv
        )

        # Delete frozen copy to free GPU memory
        del frozen_model
        torch.cuda.empty_cache()

        return detached_kv

    def _evaluate_spearman(self, dataset, past_key_values):
        self.model.eval()
        completion_ids = self._tokenize_variants(dataset.sequences)
        scores = score_variants_no_grad(
            self.model,
            past_key_values,
            completion_ids,
            batch_size=getattr(self.config, "eval_batch_size", 8),
        )
        corr, _ = spearmanr(scores, dataset.fitness_values)
        return corr

    def train(self, train_dataset, val_dataset, save_dir=None):
        """Run ranking-based fine-tuning with frozen context embeddings.

        Per Hawkins-Hooker et al. (Appendix A.2):
        1. Compute MSA context KV cache ONCE with frozen encoder
        2. Fine-tune decoder using Bradley-Terry loss on frozen context
        3. Early stopping on validation Spearman
        """
        lr = getattr(self.config, "lr", 1e-5)
        max_epochs = getattr(self.config, "max_epochs", 50)
        batch_size = getattr(self.config, "batch_size", 32)
        sub_batch_size = getattr(self.config, "sub_batch_size", 4)
        patience = getattr(self.config, "patience", 10)

        # Step 1: Compute frozen KV cache ONCE
        prompt_ids = self._build_prompt_ids(seed=42)
        frozen_kv = self._compute_frozen_kv_cache(prompt_ids)

        # Step 2: Set up optimizer on the decoder (all model params)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        best_val_spearman = -float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val_spearman": []}

        n_train = len(train_dataset)
        all_sequences = train_dataset.sequences
        all_fitness = torch.tensor(
            train_dataset.fitness_values, dtype=torch.float32, device=self.device
        )

        print(f"Starting fine-tuning: {n_train} train, {len(val_dataset)} val sequences")
        print(f"  lr={lr}, batch_size={batch_size}, max_epochs={max_epochs}")

        for epoch in range(max_epochs):
            self.model.train()
            epoch_losses = []

            perm = torch.randperm(n_train)

            for batch_start in range(0, n_train, batch_size):
                batch_idx = perm[batch_start : batch_start + batch_size]
                batch_seqs = [all_sequences[i] for i in batch_idx]
                batch_fitness = all_fitness[batch_idx]

                completion_ids = self._tokenize_variants(batch_seqs)

                # Score using FROZEN KV cache (never recomputed)
                scores = score_variants_differentiable(
                    self.model,
                    frozen_kv,
                    completion_ids,
                    sub_batch_size=sub_batch_size,
                )

                loss = bradley_terry_loss(scores, batch_fitness)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_losses.append(loss.item())

                # NOTE: No re-caching! frozen_kv stays fixed throughout training.

            mean_loss = np.mean(epoch_losses)
            history["train_loss"].append(mean_loss)

            # Validation (uses frozen KV cache with updated decoder)
            val_spearman = self._evaluate_spearman(val_dataset, frozen_kv)
            history["val_spearman"].append(val_spearman)

            print(
                f"  Epoch {epoch+1}/{max_epochs}: "
                f"loss={mean_loss:.4f}, val_spearman={val_spearman:.4f}"
            )

            if val_spearman > best_val_spearman:
                best_val_spearman = val_spearman
                patience_counter = 0
                self.best_state_dict = copy.deepcopy(self.model.state_dict())
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(save_dir, "best_model.pt"),
                    )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # Restore best model
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
        print(f"Best val Spearman: {best_val_spearman:.4f}")
        return history
