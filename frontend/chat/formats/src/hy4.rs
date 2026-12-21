//! Hy4 reply format and dialect.

tessera_chat::reply_format!("hy4", 40, include_str!("../hy4.json"));

tessera_chat::dialect!("hy4", tag_suffix: Some(":opensource"));
