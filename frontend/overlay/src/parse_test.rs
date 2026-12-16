use crate::Modules;

/// Kohya and `model.` stems name the model's modules.
#[test]
fn names_modules() {
    let names = [
        "layers.0.attention.qkv",
        "layers.0.attention.to_out.0",
        "a.b_c",
        "a_b.c",
    ];
    let modules = Modules::new(names.map(String::from));
    let find = |s: &str| modules.find(s).map_err(|e| e.to_string());
    let qkv = "layers.0.attention.qkv";
    assert_eq!(find("lora_unet_layers_0_attention_qkv").unwrap(), qkv);
    let out = find("lora_unet_layers_0_attention_to_out_0.bias").unwrap();
    assert_eq!(out, "layers.0.attention.to_out.0.bias");
    assert_eq!(find("model.layers.0.attention.qkv").unwrap(), qkv);
    assert!(find("lora_unet_a_b_c").unwrap_err().contains("several"));
    let stray = find("lora_unet_layers_0_attention_q").unwrap_err();
    assert!(stray.contains("`lora_unet_layers_0_attention_q` names no module"));
}
