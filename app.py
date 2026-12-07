import copy
import json
import re
import uuid
from pathlib import Path

import streamlit as st
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASET_ID = "NPCI/tau-indian-banking"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@st.cache_resource(show_spinner="Loading the local language model (first run may take a few minutes)...")
def load_local_llm():
    """Downloads open model weights once, then runs inference locally. No inference API is used."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device
