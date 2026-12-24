//! homr's objects as reference/record_stages.py writes them: a class is a JSON object with its name under "class" and
//! its fields, arrays and enum members are objects with one key.
use crate::{Array, Stage};
use serde_json::Value;
use std::collections::BTreeMap;

/// A value of a recording, together with the arrays it may refer to.
#[derive(Clone, Copy)]
pub struct Record<'a> {
    pub json: &'a Value,
    arrays: &'a BTreeMap<String, Array>,
}

impl Stage {
    /// A top-level value of the recording.
    pub fn record(&self, name: &str) -> Record<'_> {
        Record { json: &self.json, arrays: &self.arrays }.field(name)
    }
}

impl<'a> Record<'a> {
    fn wrong(&self, expected: &str) -> ! {
        let text: String = self.json.to_string().chars().take(200).collect();
        panic!("not {expected}: {text}")
    }

    fn with(&self, json: &'a Value) -> Record<'a> {
        Record { json, arrays: self.arrays }
    }

    /// A field of an object, or a value of a dictionary.
    pub fn field(&self, name: &str) -> Record<'a> {
        self.with(self.json.get(name).unwrap_or_else(|| self.wrong(&format!("an object with {name}"))))
    }

    pub fn class(&self) -> &'a str {
        self.json.get("class").and_then(Value::as_str).unwrap_or_else(|| self.wrong("an object of homr"))
    }

    /// The fields of an object of the class `name`. Fails when they are others than `fields`, so that none is
    /// overlooked.
    pub fn fields<const N: usize>(&self, name: &str, fields: [&str; N]) -> [Record<'a>; N] {
        assert_eq!(self.class(), name);
        let mut recorded: Vec<&str> = self.json.as_object().unwrap().keys().map(String::as_str).collect();
        recorded.retain(|&f| f != "class");
        let mut expected = fields.to_vec();
        recorded.sort();
        expected.sort();
        assert_eq!(recorded, expected, "fields of {name}");
        fields.map(|f| self.field(f))
    }

    pub fn is_none(&self) -> bool {
        self.json.is_null()
    }

    /// None for Python's None.
    pub fn some(&self) -> Option<Record<'a>> {
        (!self.is_none()).then_some(*self)
    }

    /// The items of a list or a tuple.
    pub fn items(&self) -> Vec<Record<'a>> {
        self.json.as_array().unwrap_or_else(|| self.wrong("a list")).iter().map(|v| self.with(v)).collect()
    }

    /// A list, with each item turned into something else.
    pub fn list<T>(&self, f: impl Fn(Record<'a>) -> T) -> Vec<T> {
        self.items().into_iter().map(f).collect()
    }

    /// A number, whole or not. NaN and the infinities are recorded as text.
    pub fn f64(&self) -> f64 {
        let text = self.json.as_str().and_then(|s| s.parse().ok());
        self.json.as_f64().or(text).unwrap_or_else(|| self.wrong("a number"))
    }

    pub fn i32(&self) -> i32 {
        self.json.as_i64().and_then(|v| v.try_into().ok()).unwrap_or_else(|| self.wrong("a whole number"))
    }

    pub fn bool(&self) -> bool {
        self.json.as_bool().unwrap_or_else(|| self.wrong("a boolean"))
    }

    pub fn str(&self) -> &'a str {
        self.json.as_str().unwrap_or_else(|| self.wrong("text"))
    }

    /// Two numbers.
    pub fn pair(&self) -> (f64, f64) {
        let [x, y] = self.items()[..] else { self.wrong("a pair") };
        (x.f64(), y.f64())
    }

    /// The name of an enum member, such as StemDirection.UP.
    pub fn enum_member(&self) -> &'a str {
        self.field("enum").str()
    }

    pub fn array(&self) -> &'a Array {
        &self.arrays[self.field("array").str()]
    }
}
