import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from transformers import AutoTokenizer
import numpy as np

from common.data import load_indicvoices, load_rasa, text_column

class IndicVoicesCLAPDataset(Dataset):
    def __init__(self, dataset_name, split="train", target_sr=16000, max_audio_len=13, max_text_len=128, muril_model_name="google/muril-base-cased", gender="both", limit=None):
        if dataset_name == "indicvoices":
            # Never gender-filtered: the fixed out-of-domain probe.
            self.dataset = load_indicvoices(split, limit=limit)
        elif dataset_name == "rasa":
            self.dataset = load_rasa(split, gender, limit=limit)
        else:
            raise ValueError(f"Unknown dataset {dataset_name!r}")
        self.dataset_name = dataset_name
        self.gender = gender
        self.target_sr = target_sr
        self.max_audio_len = max_audio_len
        self.max_text_len = max_text_len
        
        self.tokenizer = AutoTokenizer.from_pretrained(muril_model_name)
        
        # Audio length in samples (16.384s @ 16000Hz with 256 hop = 1024 frames)
        self.max_samples = int(target_sr * max_audio_len)

    def __len__(self):
        return len(self.dataset)

    def clean_text(self, text):
        return text.strip()

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # 1. Process Audio
        audio_array = item['audio']['array']
        orig_sr = item['audio']['sampling_rate']
        
        audio_tensor = torch.from_numpy(audio_array).float()
        
        # Resample using stateless functional for efficiency
        if orig_sr != self.target_sr:
            audio_tensor = F.resample(audio_tensor, orig_sr, self.target_sr)
        
        if audio_tensor.ndim > 1:
            audio_tensor = audio_tensor[0] # Take first channel if multi-channel

        # Pad or truncate to ensure exactly max_samples
        if audio_tensor.shape[0] > self.max_samples:
            audio_tensor = audio_tensor[:self.max_samples]
        else:
            padding = self.max_samples - audio_tensor.shape[0]
            audio_tensor = torch.nn.functional.pad(audio_tensor, (0, padding))
            
        # 3. Process Text
        text = self.clean_text(item[text_column(self.dataset_name)])
        tokens = self.tokenizer(
            text, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_text_len, 
            return_tensors="pt"
        )
        
        return {
            "mel_spec": audio_tensor,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0)
        }

def get_dataloader(split="train", batch_size=128, num_workers=4, gender="both", limit=None):
    dataset = IndicVoicesCLAPDataset(dataset_name="rasa", split=split, gender=gender, limit=limit)

    return DataLoader(dataset, batch_size=batch_size, shuffle=(split=="train"), num_workers=num_workers)