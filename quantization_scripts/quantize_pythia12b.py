import torch
from transformers import GPTNeoXForCausalLM, AutoTokenizer, BitsAndBytesConfig
import argparse
import os

# https://huggingface.co/docs/transformers/v5.0.0rc0/en/main_classes/quantization#transformers.BitsAndBytesConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize Pythia-12B model with specified quantization mode.")
    parser.add_argument("--quant_mode", type=str, required=True, choices=["nf4bit", "fp4bit", "8bit"], 
                        help="Quantization mode: 'nf4bit', 'fp4bit', or '8bit'")
    parser.add_argument("--model_name", type=str, required=True, 
                        help="Name of the model directory (e.g., 'pythia-12b-deduped-step143000')")
    default_models_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
    parser.add_argument("--models_path", type=str, default=default_models_path, 
                        help="Path to the models directory (default: ../models relative to script)")
    
    return parser.parse_args()

def main():
    args = parse_args()

    quant_mode = args.quant_mode
    model_name = args.model_name
    models_path = args.models_path

    local_path = os.path.join(models_path, model_name)
    output_dir = os.path.join(models_path, f"{model_name}-{quant_mode}")

    print(f"Configuring for {quant_mode} quantization...")

    if quant_mode == "nf4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )
    elif quant_mode == "fp4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )
    elif quant_mode == "8bit":
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )
    else:
        raise ValueError("quant_mode must be 'nf4bit', 'fp4bit', or '8bit'")

    print(f"Loading model from: {local_path}")
    model = GPTNeoXForCausalLM.from_pretrained(
        local_path,
        quantization_config=bnb_config,
        device_map="auto"
    )

    print(f"Saving quantized model to: {output_dir}")
    model.save_pretrained(output_dir)

    print(f"Loading tokenizer from: {local_path}")
    tokenizer = AutoTokenizer.from_pretrained(local_path)
    tokenizer.save_pretrained(output_dir)

    print("Done!")

if __name__ == "__main__":
    main()
