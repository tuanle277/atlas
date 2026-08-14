//! Price-time priority L3 book — Rust hot path.

use std::collections::{BTreeMap, HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct Order {
    pub id: u64,
    pub buy: bool,
    pub price: i64, // ticks
    pub qty: i64,
}

#[derive(Default)]
pub struct Book {
    bids: BTreeMap<i64, VecDeque<Order>>, // price → queue (desc via rev iter)
    asks: BTreeMap<i64, VecDeque<Order>>,
    orders: HashMap<u64, (bool, i64)>, // id → (buy, price)
}

impl Book {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, o: Order) {
        self.orders.insert(o.id, (o.buy, o.price));
        let book = if o.buy { &mut self.bids } else { &mut self.asks };
        book.entry(o.price).or_default().push_back(o);
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        let Some((buy, price)) = self.orders.remove(&id) else {
            return false;
        };
        let book = if buy { &mut self.bids } else { &mut self.asks };
        if let Some(q) = book.get_mut(&price) {
            q.retain(|o| o.id != id);
            if q.is_empty() {
                book.remove(&price);
            }
        }
        true
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids.keys().next_back().copied()
    }

    pub fn best_ask(&self) -> Option<i64> {
        self.asks.keys().next().copied()
    }

    /// Market buy walking asks; returns (filled_qty, notional_ticks)
    pub fn market_buy(&mut self, mut qty: i64) -> (i64, i64) {
        let mut filled = 0i64;
        let mut notional = 0i64;
        let prices: Vec<i64> = self.asks.keys().copied().collect();
        for px in prices {
            if qty <= 0 {
                break;
            }
            let Some(q) = self.asks.get_mut(&px) else { continue };
            while qty > 0 {
                let Some(front) = q.front_mut() else { break };
                let take = front.qty.min(qty);
                front.qty -= take;
                qty -= take;
                filled += take;
                notional += take * px;
                if front.qty == 0 {
                    let id = front.id;
                    q.pop_front();
                    self.orders.remove(&id);
                } else {
                    break;
                }
            }
            if q.is_empty() {
                self.asks.remove(&px);
            }
        }
        (filled, notional)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_best() {
        let mut b = Book::new();
        b.add(Order { id: 1, buy: true, price: 100, qty: 10 });
        b.add(Order { id: 2, buy: false, price: 101, qty: 5 });
        assert_eq!(b.best_bid(), Some(100));
        assert_eq!(b.best_ask(), Some(101));
    }
}
