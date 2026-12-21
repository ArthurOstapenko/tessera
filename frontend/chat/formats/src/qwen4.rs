//! Qwen4 dialect.

tessera_chat::dialect!(
    "qwen4",
    data_tokenizers: &["Qwen4Tokenizer"],
    data_types: &[
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
    ],
    data_classes: &[
        "Qwen4ForConditionalGeneration",
        "Qwen4ForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ],
);
