"""MOSAIC inference architecture for strict offline loading of the released checkpoint.
Scientific forward/encoder mathematics are unchanged from verified dev2.
Project-owner publication authorization is recorded in RELEASE_AUTHORIZATION.json.
Apache License 2.0 applies to MOSAIC-specific software; third-party notices retain their scope.
"""

import math
from dataclasses import dataclass

import torch
from transformers import ModernBertConfig, ModernBertModel


@dataclass
class FoundationBertConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    hidden_dropout_prob: float
    attention_probs_dropout_prob: float
    pad_token_id: int
    classifier_dropout: float
    max_position_embeddings: int
    contrastive_temperature: float
    loss_weights: dict
    use_xval_loss: bool = True
    use_mlm_loss: bool = True
    use_regression_loss: bool = False
    use_contrastive_loss: bool = False
    transform_numeric: bool = False
    use_sdpa_attention: bool = True

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__.keys()}


class FoundationBert(ModernBertModel):
    def __init__(
        self,
        config: FoundationBertConfig = None,
        use_mlm_loss: bool = False,
        use_regression_loss: bool = True,
        use_contrastive_loss: bool = False,
        use_xval_loss: bool = False,
        transform_numeric: bool = False,
        *args,
        **kwargs,
    ):
        self.gconfig = config
        bert_conf = ModernBertConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            hidden_dropout_prob=config.hidden_dropout_prob,
            attention_probs_dropout_prob=config.attention_probs_dropout_prob,
            pad_token_id=config.pad_token_id,
            max_position_embeddings=config.max_position_embeddings,
            _attn_implementation="sdpa",
        )
        self.gconfig.transform_numeric = transform_numeric
        super().__init__(bert_conf)
        self.embeddings.requires_grad_(False)
        try:
            if (
                not self.gconfig.use_mlm_loss
                and (not self.gconfig.use_regression_loss)
                and (not self.gconfig.use_contrastive_loss)
            ):
                raise ValueError("At least one loss must be enabled")
            self.loss_mod = (
                float(self.gconfig.use_mlm_loss)
                + float(self.gconfig.use_regression_loss)
                + float(self.gconfig.use_contrastive_loss)
                + float(self.gconfig.use_xval_loss)
            )
        except:
            self.gconfig.use_mlm_loss = use_mlm_loss
            self.gconfig.use_regression_loss = use_regression_loss
            self.gconfig.use_contrastive_loss = use_contrastive_loss
            self.gconfig.use_xval_loss = use_xval_loss
            self.loss_mod = (
                float(self.gconfig.use_mlm_loss)
                + float(self.gconfig.use_regression_loss)
                + float(self.gconfig.use_contrastive_loss)
                + float(self.gconfig.use_xval_loss)
            )
        self.dataset_path = kwargs.get("dataset_path", None)
        self.vector_shape = kwargs["vector_shape"]
        self.scalar_shape = kwargs["scalar_shape"]
        self.mask_token = kwargs["mask_token"]
        self.sed_patch_size = int(kwargs.get("sed_patch_size", 100))
        if self.sed_patch_size <= 0:
            raise ValueError("sed_patch_size must be positive")
        self.modalscalars = [m if m in self.vector_shape else "scalars" for m in self.modalities]
        self.modalscalars = list(dict.fromkeys(self.modalscalars))
        self.embedding = torch.nn.ModuleDict()
        self.num_head = torch.nn.ModuleDict()
        for modality in self.modalscalars:
            input_width = self.sed_patch_size if modality == "SED" else 1
            output_width = self.sed_patch_size if modality == "SED" else 1
            self.embedding[modality] = torch.nn.Linear(input_width, config.hidden_size)
            self.num_head[modality] = torch.nn.Sequential(
                torch.nn.Linear(config.hidden_size, config.hidden_size),
                torch.nn.LayerNorm(config.hidden_size),
                torch.nn.GELU(),
                torch.nn.Linear(config.hidden_size, config.hidden_size // 2),
                torch.nn.GELU(),
                torch.nn.Linear(config.hidden_size // 2, output_width),
            )
        self.embed_dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.distributed_loss = False

    @property
    def modalities(self):
        return self.vector_shape | self.scalar_shape

    def pool_output(
        self, embeddings: torch.Tensor, attention_mask: torch.Tensor, use_last: bool = False
    ) -> torch.Tensor:
        """Average pool the hidden states using the attention mask.

        Parameters
        ----------
        embeddings : torch.Tensor
            The hidden states to pool (B, SeqLen, HiddenDim).
        attention_mask : torch.Tensor
            The attention mask for the hidden states (B, SeqLen).

        Returns
        -------
        torch.Tensor
            The pooled embeddings (B, HiddenDim).
        """
        sl_mod = 1 if use_last else 2
        seq_lengths = attention_mask.sum(axis=1)
        new_attention = attention_mask.clone()
        new_attention[:, 0] = attention_mask[:, 0] * 0
        new_attention[:, seq_lengths - sl_mod] = 0 * attention_mask[:, seq_lengths - sl_mod]
        pool_mask = new_attention.unsqueeze(-1).expand(embeddings.shape).to(embeddings.device)
        sum_embeds = torch.sum(embeddings * pool_mask, 1)
        seq_lengths = torch.clamp(seq_lengths, min=1).unsqueeze(-1)
        return sum_embeds / seq_lengths

    def last_token_pool(
        self, embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Pool the last hidden states using the attention mask.

        Parameters
        ----------
        embeddings : torch.Tensor
            The last hidden states to pool (B, SeqLen, HiddenDim).
        attention_mask : torch.Tensor
            The attention mask for the hidden states (B, SeqLen).

        Returns
        -------
        torch.Tensor
            The pooled embeddings (B, HiddenDim).
        """
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return embeddings[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = embeddings.shape[0]
            return embeddings[torch.arange(batch_size, device=embeddings.device), sequence_lengths]

    def forward(
        self,
        inputs,
        return_logits=True,
        return_input_label_mapping=False,
        return_modality_embeddings=False,
        return_unified_embedding=False,
    ):
        """
        Forward pass that computes predictions for each modality.

        Args:
            input_label_mapping (dict): A dictionary containing inputs and labels for different modalities.

        Returns:
            outputs (dict): A dictionary containing the logits and error logits for each modality.
        """
        x, input_label_mapping = self.encode_hidden_states(inputs)
        start = 0
        outputs = {}
        pooled_embedding = {}
        modality_embeddings_for_unified = []
        for tgt_modality in self.modalscalars:
            length = input_label_mapping[tgt_modality]["token_length"]
            x_t = x[:, start : start + length, :]
            start += length
            if return_logits:
                logits = self.num_head[tgt_modality](x_t)
                if tgt_modality == "SED":
                    original_length = input_label_mapping[tgt_modality]["input"].shape[1]
                    logits = logits.flatten(start_dim=1)[:, :original_length]
                outputs[f"{tgt_modality}_logits"] = logits
            if return_modality_embeddings or return_unified_embedding:
                pooled_embedding[tgt_modality] = x_t.mean(dim=1)
                modality_embeddings_for_unified.append(pooled_embedding[tgt_modality])
        if return_unified_embedding:
            pooled_embedding["unified"] = torch.stack(modality_embeddings_for_unified, dim=0).mean(
                dim=0
            )
        if pooled_embedding:
            outputs["pooled_embedding"] = pooled_embedding
        if return_input_label_mapping:
            outputs["input_label_mapping"] = input_label_mapping
        return outputs

    def encode_hidden_states(self, inputs):
        """
        Encode all available modality/scalar inputs into shared hidden states.

        Returns
        -------
        hidden_states : torch.Tensor
            Shape: (B, total_seq_len, H)
        input_label_mapping : dict
            Mapping used to recover each modality segment.
        """
        input_label_mapping = {}
        combined = []
        combined_valid = []
        for src_modality in self.modalscalars:
            input_label_mapping[src_modality] = {
                "input": inputs[f"input_{src_modality}"],
                "labels": inputs[f"labels_{src_modality}"],
            }
            input_data = input_label_mapping[src_modality]["input"]
            label = input_label_mapping[src_modality]["labels"]
            valid = inputs.get(f"valid_{src_modality}")
            if valid is None:
                valid = torch.ones_like(input_data, dtype=torch.bool)
            else:
                valid = valid.to(dtype=torch.bool)
                if valid.shape != input_data.shape:
                    raise ValueError(
                        f"valid_{src_modality} shape {tuple(valid.shape)} does not match input shape {tuple(input_data.shape)}"
                    )
                input_label_mapping[src_modality]["valid"] = valid
            input_data = torch.where(
                label | ~valid, torch.full_like(input_data, float(self.mask_token)), input_data
            )
            if src_modality == "SED":
                patch_count = math.ceil(input_data.shape[1] / self.sed_patch_size)
                padded_length = patch_count * self.sed_patch_size
                sed_padding = torch.zeros_like(input_data, dtype=torch.bool)
                if padded_length != input_data.shape[1]:
                    pad_width = padded_length - input_data.shape[1]
                    input_data = torch.nn.functional.pad(input_data, (0, pad_width), value=0.0)
                    sed_padding = torch.nn.functional.pad(sed_padding, (0, pad_width), value=True)
                input_label_mapping[src_modality]["sed_padding"] = sed_padding
                x = self.embedding[src_modality](
                    input_data.reshape(input_data.shape[0], patch_count, self.sed_patch_size)
                )
                valid = (
                    torch.nn.functional.pad(valid, (0, padded_length - valid.shape[1]), value=False)
                    .reshape(valid.shape[0], patch_count, self.sed_patch_size)
                    .any(dim=-1)
                )
            else:
                x = self.embedding[src_modality](input_data.unsqueeze(-1))
                x = torch.nn.functional.silu(x)
            input_label_mapping[src_modality]["token_length"] = x.shape[1]
            combined.append(x)
            combined_valid.append(valid)
        combined = torch.cat(combined, dim=1)
        attention_valid = torch.cat(combined_valid, dim=1)
        position_ids = torch.arange(combined.size(1), device=combined.device).unsqueeze(0)
        combined = self.embed_dropout(combined)
        attention_mask, sliding_window_mask = self._update_attention_mask(
            attention_valid, output_attentions=False
        )
        hidden_states = combined
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                sliding_window_mask=sliding_window_mask,
                position_ids=position_ids,
            )[0]
        hidden_states = self.final_norm(hidden_states)
        return (hidden_states, input_label_mapping)
