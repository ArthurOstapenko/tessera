//! GLM 5.3 reply format and dialect.

tessera_chat::reply_format!("glm53", 30, include_str!("../glm53.json"));

tessera_chat::dialect!(
    "glm53",
    prompt_prefix: Some("[gMASK]<sop>"),
    effort_header: Some("<|system|>Reasoning Effort: "),
);
