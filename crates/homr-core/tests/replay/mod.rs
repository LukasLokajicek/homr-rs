//! A host that answers with recorded scores and keeps what the networks were given.
use homr_core::{DecodedStaff, Error, Network, Networks, Tensor};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

pub type Call = (Network, Vec<(&'static str, Tensor)>);

pub struct Replay {
    answers: RefCell<VecDeque<Vec<Tensor>>>,
    calls: RefCell<Vec<Call>>,
}

impl Replay {
    pub fn new(answers: Vec<Vec<Tensor>>) -> Self {
        Replay { answers: RefCell::new(answers.into()), calls: RefCell::default() }
    }

    /// The calls, once all answers were asked for.
    pub fn calls(self) -> Vec<Call> {
        assert!(self.answers.into_inner().is_empty(), "homr runs a network more often");
        self.calls.into_inner()
    }
}

impl Networks for Replay {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        self.calls.borrow_mut().push((network, inputs));
        Ok(self.answers.borrow_mut().pop_front().expect("homr does not run a network here"))
    }

    async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
        panic!("not the transformer")
    }
}

/// The result of a future that never waits.
pub fn ready<T>(future: impl Future<Output = T>) -> T {
    match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("a replayed network never waits"),
    }
}
