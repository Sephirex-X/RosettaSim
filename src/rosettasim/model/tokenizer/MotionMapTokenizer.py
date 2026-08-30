import os
from typing import Dict, Optional, Tuple

import torch
from omegaconf import DictConfig
from torch import Tensor
from torch_geometric.data import HeteroData
from transformers.tokenization_utils import AddedToken, PreTrainedTokenizer

from src.rosettasim.model.tokenizer.token_processor import TokenProcessor

VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "merges_file": "merges.txt",
}
class MotionMapTokenizer(PreTrainedTokenizer):
    '''
        based on Qwen2Tokenizer
        Here is our defined special tokens:
        2048 <|mapstart|>
        2049 <|mapend|>
        2050 <|agentstart|>
        2051 <|agentend|> --> eos
        2052 <|padding|> --> unk, pad
    '''
    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["tokenized_map", "tokenized_motion"]
    def __init__(self, 
                map_token_file,
                agent_token_file,
                map_token_sampling,
                agent_token_sampling,
                errors="replace",
                unk_token="<|padding|>",
                bos_token=None,
                eos_token="<|agentend|>",
                pad_token="<|padding|>",
                clean_up_tokenization_spaces=False,
                split_special_tokens=False,
                compute_dtype=torch.float64,
                **kwargs):
        self.compute_dtype = compute_dtype
        # Qwen vocab does not contain control tokens; added tokens need to be special
        bos_token = (
            AddedToken(bos_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(bos_token, str)
            else bos_token
        )
        eos_token = (
            AddedToken(eos_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(eos_token, str)
            else eos_token
        )
        unk_token = (
            AddedToken(unk_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(unk_token, str)
            else unk_token
        )
        pad_token = (
            AddedToken(pad_token, lstrip=False, rstrip=False, special=True, normalized=False)
            if isinstance(pad_token, str)
            else pad_token
        )

        self.token_processor = TokenProcessor(
            map_token_file=map_token_file,
            agent_token_file=agent_token_file,
            map_token_sampling=DictConfig(map_token_sampling),
            agent_token_sampling=DictConfig(agent_token_sampling)).to(kwargs.get('device', 'cpu'))


        super().__init__(
            errors=errors,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            unk_token=unk_token,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            split_special_tokens=split_special_tokens,
            map_token_file=map_token_file,
            agent_token_file=agent_token_file,
            map_token_sampling=map_token_sampling,
            agent_token_sampling=agent_token_sampling,
            **kwargs,
        )
    @property
    def vocab_size(self) -> int:
        return self.token_processor.n_token_agent # +5 special tokens?

    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer.get_vocab
    def get_vocab(self):
        # return dict(self.encoder, **self.added_tokens_encoder)
        return dict(**self.added_tokens_encoder)


    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer.bpe
    def bpe(self, token):
        raise NotImplementedError

    # Copied from smart.tokens.token_processor.TokenProcessor.forward
    def _tokenize(self, data: HeteroData) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Tokenize traffic scene."""
        if not isinstance(data, HeteroData):
            data = HeteroData(data)
        tokenized_map, tokenized_agent = self.token_processor(data)
        return tokenized_map, tokenized_agent

    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer._convert_token_to_id
    def _convert_token_to_id(self, token):
        """Converts a token (str) in an id using the vocab."""
        raise NotImplementedError('_convert_token_to_id not implemented')

    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer._convert_id_to_token
    def _convert_id_to_token(self, index):
        """Converts an index (integer) in a token (str) using the vocab."""
        raise NotImplementedError('_convert_id_to_token not implemented')

    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer.convert_tokens_to_string
    def convert_tokens_to_string(self, tokens):
        """Converts a sequence of tokens (string) in a single string."""
        raise NotImplementedError('convert_tokens_to_string not implemented')

    def decode(
        self,
        token_ids,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: Optional[bool] = False,
        spaces_between_special_tokens: bool = False,
        **kwargs,
    ) -> str:
        # `spaces_between_special_tokens` defaults to True for _decode in slow tokenizers
        # and cannot be configured elsewhere, but it should default to False for Qwen2Tokenizer
        raise NotImplementedError('decode not implemented')

    # Copied from transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer.save_vocabulary
    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> tuple[str]:
        # save a dummy file since the vocab is not used
        vocab_file = os.path.join(
            save_directory, (filename_prefix + "-" if filename_prefix else "") + VOCAB_FILES_NAMES["vocab_file"]
        )
        merge_file = os.path.join(
            save_directory, (filename_prefix + "-" if filename_prefix else "") + VOCAB_FILES_NAMES["merges_file"]
        )
        return vocab_file, merge_file
        

    def prepare_for_tokenization(self, text, **kwargs):
        raise NotImplementedError('prepare_for_tokenization not implemented')

__all__ = ["MotionMapTokenizer"]
