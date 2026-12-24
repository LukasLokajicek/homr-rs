//! Python's fractions.Fraction for the lengths of notes and measures.
use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Always in lowest terms, with a denominator above zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fraction {
    numerator: i64,
    denominator: i64,
}

impl Fraction {
    pub const ZERO: Fraction = Fraction { numerator: 0, denominator: 1 };
    pub const ONE: Fraction = Fraction { numerator: 1, denominator: 1 };

    /// Panics for a denominator of zero; see `checked`.
    pub fn new(numerator: i64, denominator: i64) -> Fraction {
        Fraction::checked(numerator, denominator).expect("a fraction needs a denominator")
    }

    /// None where Python raises ZeroDivisionError.
    pub fn checked(numerator: i64, denominator: i64) -> Option<Fraction> {
        (denominator != 0).then(|| Fraction::reduced(numerator as i128, denominator as i128))
    }

    /// Products of two fractions fit in 128 bits. The lengths of a page stay far below 64 bits once reduced.
    fn reduced(numerator: i128, denominator: i128) -> Fraction {
        assert!(denominator != 0, "division of a fraction by zero");
        let (mut a, mut b) = (numerator.abs(), denominator.abs());
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let divisor = a * denominator.signum();
        let fit = |v: i128| i64::try_from(v).expect("a fraction beyond 64 bits");
        Fraction { numerator: fit(numerator / divisor), denominator: fit(denominator / divisor) }
    }

    pub fn numerator(&self) -> i64 {
        self.numerator
    }

    pub fn denominator(&self) -> i64 {
        self.denominator
    }

    pub fn abs(self) -> Fraction {
        Fraction { numerator: self.numerator.abs(), ..self }
    }

    /// int(): towards zero.
    pub fn trunc(self) -> i64 {
        self.numerator / self.denominator
    }

    /// round(): halves go to the even neighbour.
    pub fn round(self) -> i64 {
        let floor = self.numerator.div_euclid(self.denominator);
        let twice_the_rest = 2 * self.numerator.rem_euclid(self.denominator) as i128;
        match twice_the_rest.cmp(&(self.denominator as i128)) {
            Ordering::Less => floor,
            Ordering::Greater => floor + 1,
            Ordering::Equal => floor + (floor & 1),
        }
    }

    pub fn to_f64(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }

    /// np.median, which stays exact for fractions. None without values.
    pub fn median(values: &[Fraction]) -> Option<Fraction> {
        let mut sorted = values.to_vec();
        sorted.sort();
        let middle = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            Some(sorted[middle])
        } else {
            Some((*sorted.get(middle.checked_sub(1)?)? + sorted[middle]) / Fraction::from(2))
        }
    }
}

impl From<i64> for Fraction {
    fn from(whole: i64) -> Self {
        Fraction { numerator: whole, denominator: 1 }
    }
}

impl Add for Fraction {
    type Output = Fraction;
    fn add(self, o: Fraction) -> Fraction {
        let (n, d) = (self.numerator as i128, self.denominator as i128);
        Fraction::reduced(n * o.denominator as i128 + o.numerator as i128 * d, d * o.denominator as i128)
    }
}

impl Neg for Fraction {
    type Output = Fraction;
    fn neg(self) -> Fraction {
        Fraction { numerator: -self.numerator, ..self }
    }
}

impl Sub for Fraction {
    type Output = Fraction;
    fn sub(self, o: Fraction) -> Fraction {
        self + -o
    }
}

impl Mul for Fraction {
    type Output = Fraction;
    fn mul(self, o: Fraction) -> Fraction {
        Fraction::reduced(
            self.numerator as i128 * o.numerator as i128,
            self.denominator as i128 * o.denominator as i128,
        )
    }
}

/// Panics when divided by zero.
impl Div for Fraction {
    type Output = Fraction;
    fn div(self, o: Fraction) -> Fraction {
        Fraction::reduced(
            self.numerator as i128 * o.denominator as i128,
            self.denominator as i128 * o.numerator as i128,
        )
    }
}

impl std::iter::Sum for Fraction {
    fn sum<I: Iterator<Item = Fraction>>(iter: I) -> Fraction {
        iter.fold(Fraction::ZERO, Add::add)
    }
}

impl Ord for Fraction {
    fn cmp(&self, o: &Fraction) -> Ordering {
        (self.numerator as i128 * o.denominator as i128).cmp(&(o.numerator as i128 * self.denominator as i128))
    }
}

impl PartialOrd for Fraction {
    fn partial_cmp(&self, o: &Fraction) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl fmt::Display for Fraction {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.denominator == 1 {
            write!(f, "{}", self.numerator)
        } else {
            write!(f, "{}/{}", self.numerator, self.denominator)
        }
    }
}
