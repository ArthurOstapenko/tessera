//! Loads tasks over ranks, then serves them on HTTP.

tessera_automod::dir!("src", skip = ["auth", "lower", "recall"]);
pub(crate) mod auth;
pub(crate) mod lower;
pub(crate) mod recall;
