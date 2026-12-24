//! A small xml.etree.ElementTree for MusicXML. Nothing of it depends on music.
use crate::Error;
use std::borrow::Cow;

type Name = Cow<'static, str>;

/// The tag of comments, whose text is the comment.
const COMMENT: &str = "!--";

#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub tag: Name,
    /// In the order they are written.
    pub attributes: Vec<(Name, String)>,
    /// What stands before the first child.
    pub text: Option<String>,
    /// What follows the element's end.
    pub tail: Option<String>,
    pub children: Vec<Element>,
}

impl Element {
    pub fn new(tag: impl Into<Name>) -> Self {
        Element { tag: tag.into(), attributes: Vec::new(), text: None, tail: None, children: Vec::new() }
    }

    /// Appends an empty child and returns it.
    pub fn sub(&mut self, tag: impl Into<Name>) -> &mut Element {
        self.children.push(Element::new(tag));
        self.children.last_mut().unwrap()
    }

    /// Appends a child with a text and returns it.
    pub fn sub_text(&mut self, tag: impl Into<Name>, text: impl ToString) -> &mut Element {
        let child = self.sub(tag);
        child.text = Some(text.to_string());
        child
    }

    pub fn comment(&mut self, text: String) {
        self.sub_text(COMMENT, text);
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.attributes.iter().find(|(n, _)| n == name).map(|(_, value)| value.as_str())
    }

    /// Sets an attribute. Returns the element, for more of them.
    pub fn set(&mut self, name: &'static str, value: impl ToString) -> &mut Element {
        let value = value.to_string();
        match self.attributes.iter_mut().find(|(n, _)| n == name) {
            Some(attribute) => attribute.1 = value,
            None => self.attributes.push((name.into(), value)),
        }
        self
    }

    /// The first child with a tag.
    pub fn find(&self, tag: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.tag == tag)
    }

    /// The children with a tag.
    pub fn find_all<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a Element> {
        self.children.iter().filter(move |c| c.tag == tag)
    }

    /// The text of the first child with a tag; empty without one.
    pub fn find_text(&self, tag: &str) -> &str {
        self.find(tag).and_then(|c| c.text.as_deref()).unwrap_or("")
    }

    /// This element and all below it with a tag, in the order of the document.
    pub fn iter(&self, tag: &str) -> Vec<&Element> {
        let this = Some(self).filter(|e| e.tag == tag);
        this.into_iter().chain(self.children.iter().flat_map(|c| c.iter(tag))).collect()
    }

    /// The document as Python's ElementTree.write(..., encoding="unicode") writes it, optionally with the XML
    /// declaration in front.
    pub fn serialize(&self, declaration: bool) -> String {
        let mut out = String::new();
        if declaration {
            out.push_str("<?xml version='1.0' encoding='utf-8'?>\n");
        }
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        let text = self.text.as_deref().unwrap_or("");
        if self.tag == COMMENT {
            out.extend(["<!--", text, "-->"]);
        } else {
            out.extend(["<", &self.tag]);
            for (name, value) in &self.attributes {
                out.extend([" ", name, "=\""]);
                escape(value, true, out);
                out.push('"');
            }
            if text.is_empty() && self.children.is_empty() {
                out.push_str(" />");
            } else {
                out.push('>');
                escape(text, false, out);
                self.children.iter().for_each(|child| child.write(out));
                out.extend(["</", &self.tag, ">"]);
            }
        }
        escape(self.tail.as_deref().unwrap_or(""), false, out);
    }

    /// Appends text after what is in the element so far.
    fn push_text(&mut self, text: &str) {
        if !text.is_empty() {
            let place = match self.children.last_mut() {
                Some(child) => &mut child.tail,
                None => &mut self.text,
            };
            place.get_or_insert_default().push_str(text);
        }
    }
}

fn escape(text: &str, attribute: bool, out: &mut String) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if attribute => out.push_str("&quot;"),
            '\r' if attribute => out.push_str("&#13;"),
            '\n' if attribute => out.push_str("&#10;"),
            '\t' if attribute => out.push_str("&#09;"),
            _ => out.push(c),
        }
    }
}

fn unescape(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut pieces = text.split('&');
    out.push_str(pieces.next()?);
    for piece in pieces {
        let (name, rest) = piece.split_once(';')?;
        out.push(match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let number = name.strip_prefix('#')?;
                let code = match number.strip_prefix('x') {
                    Some(hex) => u32::from_str_radix(hex, 16),
                    None => number.parse(),
                };
                char::from_u32(code.ok()?)?
            }
        });
        out.push_str(rest);
    }
    Some(out)
}

/// Reads a document as Python's ElementTree does: without comments, and with an empty text as none. Meant for MusicXML
/// written by `serialize` or another program; entities of a document type's own are not supported.
pub fn parse(text: &str) -> Result<Element, Error> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    let mut parser = Parser { rest: &text, open: vec![Element::new("")] };
    parser.run().ok_or_else(|| {
        let at = text[..text.len() - parser.rest.len()].matches('\n').count() + 1;
        Error::Unreadable(format!("not well-formed XML in line {at}"))
    })
}

struct Parser<'a> {
    rest: &'a str,
    /// The elements around the current place. The first stands for the document.
    open: Vec<Element>,
}

impl<'a> Parser<'a> {
    fn run(&mut self) -> Option<Element> {
        while let Some(start) = self.rest.find('<') {
            let (text, markup) = self.rest.split_at(start);
            self.top().push_text(&unescape(text)?);
            self.rest = markup;
            if self.skip("<!--") {
                self.until("-->")?;
            } else if self.skip("<![CDATA[") {
                let data = self.until("]]>")?;
                self.top().push_text(data);
            } else if self.skip("<?") {
                self.until("?>")?;
            } else if self.skip("<!DOCTYPE") {
                let end = self.rest.find(['>', '['])?;
                let declares = self.rest[end..].starts_with('[');
                self.until(if declares { "]" } else { ">" })?;
                if declares {
                    self.until(">")?;
                }
            } else if self.skip("</") {
                let tag = self.until(">")?.trim_end();
                self.close(Some(tag))?;
            } else {
                self.rest = &self.rest[1..];
                self.element()?;
            }
        }
        let mut document = self.open.pop().filter(|_| self.open.is_empty())?;
        let root = document.children.pop().filter(|_| document.children.is_empty())?;
        // Around the root, only white space may be left.
        let around = [document.text.as_deref(), root.tail.as_deref(), Some(self.rest)];
        let is_alone = around.iter().flatten().all(|text| text.trim().is_empty());
        is_alone.then_some(Element { tail: None, ..root })
    }

    fn top(&mut self) -> &mut Element {
        self.open.last_mut().unwrap()
    }

    /// Whether the rest starts with something, which is then behind.
    fn skip(&mut self, start: &str) -> bool {
        let rest = self.rest.strip_prefix(start);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    /// Goes past the next `end` and returns what is before it.
    fn until(&mut self, end: &str) -> Option<&'a str> {
        let (before, rest) = self.rest.split_once(end)?;
        self.rest = rest;
        Some(before)
    }

    /// Reads a start tag from its name on.
    fn element(&mut self) -> Option<()> {
        let (tag, rest) = self.rest.split_at(self.rest.find(|c: char| c.is_whitespace() || "/>=\"'<".contains(c))?);
        self.rest = rest;
        if tag.is_empty() {
            return None;
        }
        let mut element = Element::new(tag.to_string());
        loop {
            self.rest = self.rest.trim_start();
            if self.skip("/>") {
                self.open.push(element);
                return self.close(None);
            }
            if self.skip(">") {
                self.open.push(element);
                return Some(());
            }
            let name = self.until("=")?.trim_end();
            self.rest = self.rest.trim_start();
            let quote = if self.skip("\"") { "\"" } else { self.skip("'").then_some("'")? };
            let value = self.until(quote)?;
            if name.is_empty()
                || name.contains(char::is_whitespace)
                || value.contains('<')
                || element.get(name).is_some()
            {
                return None;
            }
            // Only written as numbers do line ends and tabs stay in an attribute.
            let value = unescape(&value.replace(['\n', '\t'], " "))?;
            element.attributes.push((name.to_string().into(), value));
        }
    }

    /// Ends the current element, which must have the tag if one is given.
    fn close(&mut self, tag: Option<&str>) -> Option<()> {
        let element = self.open.pop()?;
        if self.open.is_empty() || tag.is_some_and(|tag| tag != element.tag) {
            return None;
        }
        self.top().children.push(element);
        Some(())
    }
}
