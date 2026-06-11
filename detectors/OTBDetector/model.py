import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel, AutoTokenizer,AutoModel



class AVGPooler(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
    def forward(self,last_hidden_states,attention_mask):
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()    
        return torch.sum(last_hidden_states * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-5)
class CLSPooler(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.CLS=0
    def forward(self,last_hidden_states,attention_mask):
        return last_hidden_states[:,self.CLS]


class EmbBERTaConfig(PretrainedConfig):
    def __init__(
        self,
        pretrained_model="bert-base-uncased",
        pooling_module="AVGPooler",
        act_fn="ReLU",
        dropout=0.3,
        max_token_len=384,
        element2class={
            0:0,
            1:1
        },
        **kwargs
    ):
        self.pretrained_model = pretrained_model
        self.pooling_module = pooling_module
        self.act_fn = act_fn
        self.dropout = dropout
        self.max_token_len=max_token_len
        self.element2class=element2class
        super().__init__(**kwargs)

class EmbBERTa(PreTrainedModel):
    config_class = EmbBERTaConfig
    def __init__(self, config):
        super().__init__(config)
        self.transformer_module=AutoModel.from_pretrained(config.pretrained_model, use_safetensors=True)
        self.tokenizer=AutoTokenizer.from_pretrained(config.pretrained_model, use_fast=False)

        self.pooling_fn=eval(config.pooling_module)()

    def forward(self,input):

        bert_out = self.transformer_module(**input)
        out=self.pooling_fn(bert_out.last_hidden_state,input["attention_mask"])

        return out
