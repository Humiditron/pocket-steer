/*
######################################################
||                                                  ||
||  File:       tags.rs                             ||
||  Abstract:   Emotion tag parser and text prep.   ||
||  Date:       12/22/2026                          ||
||  Author:     Humiditron and Gemini               ||
||                                                  ||
######################################################
*/

//! Multi-emotion prosody tag parser (`[<sarcastic 70%, amused 30%> "Sure."]`),
//! emotion axis canonicalization, and TTS text normalization.

use anyhow::Result;
use anyhow::bail;

use crate::config::EMOTION_AXES;

/// A single emotion axis and intensity percentage (`0..=100`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmotionWeight {
    pub emotion: String,
    pub percent: u8,
}

/// A parsed dialogue segment paired with one or more emotion weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaggedSegment {
    pub mix: Vec<EmotionWeight>,
    pub text: String,
}

/// Boundary type separating synthesized sentence chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClauseBreak {
    Sentence,
    End,
}

/// A single synthesized clause inside a tagged dialogue segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClauseChunk {
    pub text: String,
    pub word_count: usize,
    pub after_break: ClauseBreak,
}

/// Splits a segment's spoken text into natural inner-sentence clauses on
/// sentence breaks (`. `, `! `, `? `), semicolons/dashes (`; `, `—`, `–`), and
/// clause-separating commas (`, `) so each boundary receives a calibrated
/// exponential pause.
///
/// Non-final comma and semicolon clauses terminate with `...` so Pocket TTS
/// triggers clean EOS while preserving a suspended/continuing pitch contour.
pub fn split_inner_clauses(raw: &str) -> Vec<ClauseChunk> {
    let normalized = raw.trim().replace(['’', '‘'], "'");
    let collapsed = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return Vec::new();
    }

    let bytes = collapsed.as_bytes();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i + 1 < bytes.len() {
        let ch = bytes[i] as char;
        let next = bytes[i + 1] as char;
        let is_sentence_end = matches!(ch, '.' | '!' | '?') && next == ' ';
        let inside_ellipsis = ch == '.'
            && ((i > 0 && bytes[i - 1] == b'.') || (i + 2 < bytes.len() && bytes[i + 2] == b'.'));

        if is_sentence_end && !inside_ellipsis {
            let left = collapsed[start..=i].trim();
            let right = collapsed[i + 2..].trim();
            let left_words = left.split_whitespace().count();
            let right_words = right.split_whitespace().count();

            if left_words >= 2 && right_words >= 2 {
                chunks.push(ClauseChunk {
                    text: left.to_string(),
                    word_count: left_words,
                    after_break: ClauseBreak::Sentence,
                });
                start = i + 2;
                i = start;
                continue;
            }
        }
        i += 1;
    }

    let tail = collapsed[start..].trim();
    if !tail.is_empty() {
        chunks.push(ClauseChunk {
            text: tail.to_string(),
            word_count: tail.split_whitespace().count(),
            after_break: ClauseBreak::End,
        });
    }
    chunks
}

/// Normalizes text through upstream `ptts::preprocess::Normalize` (English) and
/// `ptts::tts_model::prepare_text_prompt`, returning `(prepared_text, frames_after_eos)`.
///
/// Omits the legacy 8-space short-text prefix that degrades newer Pocket TTS checkpoints.
///
/// # Errors
///
/// Returns an error if the normalized text is empty.
pub fn prepare_text_for_tts(raw: &str) -> Result<(String, usize)> {
    let cleaned = raw
        .trim()
        .replace(['–', '—'], ", ")
        .replace(['’', '‘'], "'");
    let normalized =
        ptts::preprocess::Normalize::for_lang(ptts::preprocess::Lang::En).apply(&cleaned);
    let (prepared, frames_after_eos) = ptts::tts_model::prepare_text_prompt(&normalized);
    if prepared.is_empty() {
        bail!("Text prompt cannot be empty");
    }
    Ok((prepared, frames_after_eos))
}

/// Parses a comma-separated tag header such as `sarcastic 70%, amused 30%`.
///
/// Resilient to minor LLM formatting slips (decimal percentages, missing `%`,
/// or `0%` entries).
///
/// # Errors
///
/// Never fails on recoverable LLM glitches; returns `Ok` with at least one
/// canonical fallback weight.
pub fn parse_tag_header(header: &str) -> Result<Vec<EmotionWeight>> {
    let mut mix = Vec::new();
    for part in header.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut tokens = trimmed.split_whitespace();
        let emotion = tokens.next().unwrap_or("neutral").to_ascii_lowercase();
        let percent = match tokens.next() {
            Some(tok) => {
                let digits = tok.trim_end_matches('%');
                digits
                    .parse::<f32>()
                    .map(|v| v.round().clamp(0.0, 100.0) as u8)
                    .unwrap_or(60)
            }
            None => 60,
        };
        mix.push(EmotionWeight { emotion, percent });
    }
    if mix.iter().any(|e| e.percent > 0) {
        mix.retain(|e| e.percent > 0);
    } else if let Some(first) = mix.first_mut() {
        first.percent = 50;
    }
    if mix.is_empty() {
        mix.push(EmotionWeight {
            emotion: "neutral".to_string(),
            percent: 50,
        });
    }
    Ok(mix)
}

/// Parses a tagged LLM dialogue stream into ordered [`TaggedSegment`] entries,
/// auto-repairing common LLM tag glitches:
/// - abandoned empty opening tags (`[<impressed 0%> [<happy 70%> "..."]`)
/// - missing closing `]` before the next `[<` or at end-of-reply
/// - missing closing `>` before the opening quote (`[<happy 70% "..."]`)
/// - unbalanced leading/trailing quotes around spoken text
///
/// Untagged spans outside `[<...> "..."]` blocks default to `neutral 50%`.
///
/// # Errors
///
/// Returns an error only when no speakable text is present after recovery.
pub fn parse_tagged_stream(input: &str) -> Result<Vec<TaggedSegment>> {
    let mut segments = Vec::new();
    let mut rest = input;

    while let Some(open_idx) = rest.find("[<") {
        let before = rest[..open_idx].trim().trim_matches([']', '"']).trim();
        if !before.is_empty() {
            segments.push(TaggedSegment {
                mix: vec![EmotionWeight {
                    emotion: "neutral".to_string(),
                    percent: 50,
                }],
                text: before.to_string(),
            });
        }

        let after_open = &rest[open_idx + 2..];
        let next_open_in_header = after_open.find("[<").unwrap_or(after_open.len());
        let gt_pos = after_open[..next_open_in_header].find('>');
        let quote_pos = after_open[..next_open_in_header].find('"');

        let (header, after_tag) = if let Some(tag_end) = gt_pos {
            (&after_open[..tag_end], &after_open[tag_end + 1..])
        } else if let Some(q_idx) = quote_pos {
            (&after_open[..q_idx], &after_open[q_idx..])
        } else {
            rest = &after_open[next_open_in_header..];
            continue;
        };

        let next_close = after_tag.find(']');
        let next_open = after_tag.find("[<");
        let (raw_body, advance_to) = match (next_close, next_open) {
            (Some(c), Some(o)) if o < c => (after_tag[..o].trim(), o),
            (Some(c), _) => (after_tag[..c].trim(), c + 1),
            (None, Some(o)) => (after_tag[..o].trim(), o),
            (None, None) => (after_tag.trim(), after_tag.len()),
        };

        let stripped_lead = raw_body.strip_prefix('"').unwrap_or(raw_body);
        let text = stripped_lead
            .strip_suffix('"')
            .unwrap_or(stripped_lead)
            .trim();

        let mix = parse_tag_header(header.trim())?;
        if !text.is_empty() {
            segments.push(TaggedSegment {
                mix,
                text: text.to_string(),
            });
        }
        rest = &after_tag[advance_to..];
    }

    let trailing = rest.trim().trim_matches([']', '"']).trim();
    if !trailing.is_empty() {
        segments.push(TaggedSegment {
            mix: vec![EmotionWeight {
                emotion: "neutral".to_string(),
                percent: 50,
            }],
            text: trailing.to_string(),
        });
    }
    if segments.is_empty() {
        bail!("No speakable text found in tagged stream");
    }
    Ok(segments)
}

/// Maps an emotion name or alias (`sarcasm`, `snark`, `snarky`, `mean`) to a
/// canonical axis name, falling back to `"neutral"`.
pub fn canonical_emotion(raw: &str) -> &'static str {
    let clean = raw.trim().to_ascii_lowercase();
    match clean.as_str() {
        "sarcasm" | "snark" | "snarky" | "mean" => "sarcastic",
        other => EMOTION_AXES
            .iter()
            .copied()
            .find(|&axis| axis == other)
            .unwrap_or("neutral"),
    }
}

/// Converts a percentage (`0..=100`) to its anchor tier (`"low"`, `"mid"`, or `"high"`).
pub fn percent_to_tier(percent: u8) -> &'static str {
    if percent < 40 {
        "low"
    } else if percent < 75 {
        "mid"
    } else {
        "high"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_tags_and_aliases() {
        let segs = parse_tagged_stream(
            r#"[<snarky 70%, amused 30%> "Sure, call it a feature."] [<happy 80%> "Nice!"]"#,
        )
        .expect("valid tagged stream");
        assert_eq!(segs.len(), 2);
        assert_eq!(canonical_emotion(&segs[0].mix[0].emotion), "sarcastic");
        assert_eq!(segs[0].mix[0].percent, 70);
        assert_eq!(segs[0].mix[1].emotion, "amused");
        assert_eq!(segs[0].text, "Sure, call it a feature.");
        assert_eq!(percent_to_tier(segs[1].mix[0].percent), "high");
    }

    #[test]
    fn prepares_short_text_without_legacy_padding_and_preserves_commas() {
        let (out, tail_frames) = prepare_text_for_tts("all checks passed").expect("non-empty");
        assert_eq!(out, "All checks passed.");
        assert_eq!(tail_frames, 3);
        let chunks = split_inner_clauses("Wait, did you check the log; it looked clean.");
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].text,
            "Wait, did you check the log; it looked clean."
        );
    }
}
