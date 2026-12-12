import os
import sys

from transformers import AutoTokenizer

from pyro_models import PyroModel

# the repo's code. Two versions exist: learned_L checkpoints need the Nov repo/src (lpe.W), and the learned-bias
# family needs epl_a100/src (f_distance), which the Nov code dropped
KAZ_SRC = os.environ.get("KAZ_SRC", "/workspace/epl/src")


class KazModel(PyroModel):
    """A checkpoint from the Kazemnejad et al. 2023 repo (custom decoder-only T5). Runs in the repo's env (winlap WSL)."""

    def __init__(self, checkpoint_dir: str):
        sys.path.insert(0, KAZ_SRC)
        import data  # noqa: F401  the repo needs this imported first to avoid a circular import
        from models.custom_t5_decoder_only import CustomDecoderOnlyT5

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.model, info = CustomDecoderOnlyT5.from_pretrained(checkpoint_dir, output_loading_info=True)
        self.model.eval()
        # a PE parameter the code names differently is skipped silently and left random or absent: fail loudly
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError(f"{checkpoint_dir} does not match the code in {KAZ_SRC}: {info}")

    def _encode(self, text: str):
        # the repo tokenizes without special tokens; T5's default would append </s>
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
