use super::reply::{Blocks, Hit, Mode, Turns};

fn walk(hits: &[Hit]) -> Vec<Mode> {
    let mut turns = Blocks::default();
    let mut mode = Mode::Text;
    let mut seen = Vec::new();
    for &hit in hits {
        mode = turns.next(mode, hit);
        seen.push(mode);
    }
    seen
}

#[test]
fn blocks_turns() {
    use Hit::*;
    use Mode::{Calls as InCalls, Closed, Text, Thinking as Think, ToolCall as Call};
    let hits = [
        Thinking, End, ToolCall, End, Calls, ToolCall, End, ToolCall, End, End,
    ];
    let want = [
        Think, Text, Call, Text, InCalls, Call, InCalls, Call, InCalls, Text,
    ];
    assert_eq!(walk(&hits), want);
    assert_eq!(
        walk(&[Calls, ToolCall, Close, End]),
        [InCalls, Call, Closed, Closed]
    );
    assert_eq!(
        walk(&[Content, End, Thinking]),
        [Mode::Content, Text, Think]
    );
}
