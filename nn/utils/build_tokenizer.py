from tokenizers import Tokenizer, models, pre_tokenizers, decoders 
from tokenizers.trainers import BpeTrainer

from pathlib import Path


# 1. Make empty BPE model
tokenizer = Tokenizer(models.BPE(unk_token=None)) # byte-level has no UNK
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False) # ROADMAP says False!
tokenizer.decoder = decoders.ByteLevel()

# 2. Trainer - vocab 384-512, trainer includes 256 bytes
trainer = BpeTrainer(
    vocab_size=512,  # e.g. 512 = 256 bytes + 256 merges
    min_frequency=2,
    special_tokens=[], # no extra tokens for core path
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), # forces 256 byte base
    show_progress=True
)

# 3. Train ONLY on train split! Make one txt file from train region
train_files = ["data/splits/train.txt"] # never val/test
tokenizer.train(train_files, trainer)

# 4. Save + freeze
Path("tokenizer_assets/practical").mkdir(parents=True, exist_ok=True)
tokenizer.save("tokenizer_assets/practical/tokenizer.json", pretty=True)
print(f"vocab size: {tokenizer.get_vocab_size()}")

