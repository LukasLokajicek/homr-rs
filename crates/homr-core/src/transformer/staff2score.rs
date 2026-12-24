//! homr/transformer/staff2score.py and the loop of homr/transformer/decoder_inference.py: reads the image of a staff
//! symbol by symbol. The loop itself is in the decoder's file, made by tools/make_decoder_loop.py.
use super::configs::{EOS_TOKEN, MAX_SEQ_LEN};
use super::vocabulary::{tokens, Branch, Coordinates, EncodedSymbol, Token};
use crate::{DecodedStaff, Error, Networks, Tensor};
use homr_cv::Image;

/// The gray image as the encoder expects it: scaled as in its training.
fn encoder_input(image: &Image) -> Tensor {
    let scaled: [f32; 256] = std::array::from_fn(|v| ((v as f64 / 255.0 - 0.7931) / 0.1738) as f32);
    let data = image.data.iter().map(|&v| scaled[v as usize]).collect();
    Tensor { dims: vec![1, 1, image.height, image.width], data }
}

/// The token with this number. A host that gives another number did not give the decoder's answer.
fn token(branch: Branch, number: i32) -> Result<Token, Error> {
    let token = usize::try_from(number).ok().and_then(|i| tokens(branch).get(i));
    token.map(|&t| t.into()).ok_or_else(|| Error::Network(format!("The decoder gave {number}, no {branch:?} token")))
}

/// The symbols before the end token. The answer has to be whole: a host that has already given back the memory of its
/// answer passes nothing, which would otherwise read as a staff without music.
fn symbols(decoded: &DecodedStaff) -> Result<Vec<EncodedSymbol>, Error> {
    let steps = decoded.tokens.chunks_exact(6);
    if !steps.remainder().is_empty() || decoded.attention.len() != 2 * steps.len() {
        let (tokens, places) = (decoded.tokens.len(), decoded.attention.len());
        return Err(Error::Network(format!("The decoder gave {tokens} tokens and {places} coordinates")));
    }
    let mut symbols = Vec::new();
    for (step, attention) in steps.zip(decoded.attention.chunks_exact(2)) {
        if step[0] == EOS_TOKEN {
            return Ok(symbols);
        }
        symbols.push(EncodedSymbol {
            pitch: token(Branch::Pitch, step[1])?,
            lift: token(Branch::Lift, step[2])?,
            articulation: token(Branch::Articulation, step[3])?,
            slur: token(Branch::Slur, step[4])?,
            position: token(Branch::Position, step[5])?,
            coordinates: Coordinates::from_attention(attention),
            ..EncodedSymbol::new(token(Branch::Rhythm, step[0])?)
        });
    }
    if symbols.len() != MAX_SEQ_LEN {
        return Err(Error::Network(format!("The decoder stopped after {} steps without an end", symbols.len())));
    }
    Ok(symbols)
}

/// Reads a gray image of the transformer's size.
pub async fn predict(image: &Image, networks: &impl Networks) -> Result<Vec<EncodedSymbol>, Error> {
    symbols(&networks.read_staff(encoder_input(image)).await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(steps: &[[i32; 6]]) -> Result<usize, Error> {
        let decoded = DecodedStaff { tokens: steps.concat(), attention: vec![1.0; 2 * steps.len()] };
        symbols(&decoded).map(|s| s.len())
    }

    const NOTHING: [i32; 6] = [0; 6];
    const END: [i32; 6] = [EOS_TOKEN, 0, 0, 0, 0, 0];

    #[test]
    fn needs_a_whole_answer() {
        assert_eq!(read(&[END]), Ok(0));
        assert_eq!(read(&[NOTHING, NOTHING, END]), Ok(2));
        assert_eq!(read(&[NOTHING; MAX_SEQ_LEN]), Ok(MAX_SEQ_LEN));
        for steps in [&[][..], &[NOTHING], &[NOTHING; MAX_SEQ_LEN - 1], &[NOTHING; MAX_SEQ_LEN + 1]] {
            assert!(matches!(read(steps), Err(Error::Network(_))));
        }
        for (tokens, attention) in [(13, 4), (12, 3), (12, 0), (0, 4)] {
            let mut tokens = vec![0; tokens];
            tokens.extend(END);
            assert!(matches!(
                symbols(&DecodedStaff { tokens, attention: vec![0.0; attention] }),
                Err(Error::Network(_))
            ));
        }
    }

    #[test]
    fn needs_tokens_that_exist() {
        let branches =
            [Branch::Rhythm, Branch::Pitch, Branch::Lift, Branch::Articulation, Branch::Slur, Branch::Position];
        for (i, branch) in branches.into_iter().enumerate() {
            let count = tokens(branch).len() as i32;
            let mut step = NOTHING;
            step[i] = count - 1;
            assert_eq!(read(&[step, END]), Ok(1));
            for wrong in [-1, count] {
                step[i] = wrong;
                assert!(matches!(read(&[step, END]), Err(Error::Network(_))));
            }
        }
    }
}
