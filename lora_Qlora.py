from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer , BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import load_dataset
import torch

# Step 1: Model & tokenizer
# model_name = "tiiuae/falcon-rw-1b"  # Original: Use this on Google Colab with GPU
model_name = "distilgpt2"  # CPU Version: smaller model for 8GB RAM
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token  # Set pad_token to eos_token

# Step 2: Load dataset (IMDb for sentiment classification)
dataset = load_dataset("imdb")

# Step 3: Tokenization function
def tokenize(batch):
    # tokens = tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)  # Original: Use on GPU
    tokens = tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)  # CPU Version: reduced for memory
    tokens["labels"] = tokens["input_ids"]  # required for causal LM loss
    return tokens

tokenized = dataset.map(tokenize, batched=True)
tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# ============================================
# QLoRA Version (For Google Colab / NVIDIA GPU)
# Uncomment below code when running on GPU
# ============================================
# quantization_config = BitsAndBytesConfig(
#     load_in_4bit=True,  # or load_in_8bit=True
#     bnb_4bit_compute_dtype=torch.float16
# )
#
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     device_map="auto",
#     trust_remote_code=True,
#     quantization_config=quantization_config
# )
#
# # Step 5: Prepare model for 4-bit training (QLoRA)
# model = prepare_model_for_kbit_training(model)
# ============================================

# ============================================
# CPU Version (For AMD/Intel without NVIDIA GPU)
# Comment below code when running on GPU
# ============================================
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.float32,  # float32 for CPU
    low_cpu_mem_usage=True
)
# ============================================

# Step 6: Apply LoRA
lora_config = LoraConfig(
    # r=8,           # Original: Use on GPU
    # lora_alpha=16, # Original: Use on GPU
    r=4,             # CPU Version: reduced for memory
    lora_alpha=8,    # CPU Version: reduced for memory
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM,
    bias="none",
    # target_modules=["query_key_value"]  # Original: Falcon-specific (Use on GPU)
    target_modules=["c_attn", "c_proj"]   # CPU Version: GPT-2 specific
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Step 7: TrainingArguments
training_args = TrainingArguments(
    output_dir="./falcon_lora_output",
    # per_device_train_batch_size=2,      # Original: Use on GPU
    # gradient_accumulation_steps=4,      # Original: Use on GPU
    # fp16=True,                          # Original: Use on GPU
    per_device_train_batch_size=1,        # CPU Version: reduced for CPU
    gradient_accumulation_steps=8,        # CPU Version: increased to compensate
    fp16=False,                           # CPU Version: must be False for CPU
    num_train_epochs=1,
    logging_steps=10,
    save_total_limit=1,
    logging_dir="./logs",
    report_to="none"
)

# Step 8: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    # train_dataset=tokenized["train"].select(range(1000))  # Original: Use on GPU
    train_dataset=tokenized["train"].select(range(500))     # CPU Version: smaller subset for CPU
)

# Step 9: Train
trainer.train()