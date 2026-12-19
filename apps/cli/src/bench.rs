/// Aggregate timing for repeated requests. Values that were not measured are
/// `None` rather than zero.
#[derive(Debug, Default)]
pub struct BenchSummary {
    samples_ms: Vec<f64>,
    completion_tokens: u64,
    reported_tokens: bool,
}

impl BenchSummary {
    pub fn record(&mut self, latency_ms: f64, completion_tokens: Option<u64>) {
        self.samples_ms.push(latency_ms);
        if let Some(tokens) = completion_tokens {
            self.completion_tokens += tokens;
            self.reported_tokens = true;
        }
    }

    pub fn count(&self) -> usize {
        self.samples_ms.len()
    }

    pub fn completion_tokens(&self) -> u64 {
        self.completion_tokens
    }

    pub fn mean_ms(&self) -> Option<f64> {
        if self.samples_ms.is_empty() {
            return None;
        }
        Some(self.samples_ms.iter().sum::<f64>() / self.samples_ms.len() as f64)
    }

    pub fn min_ms(&self) -> Option<f64> {
        self.samples_ms.iter().copied().reduce(f64::min)
    }

    pub fn max_ms(&self) -> Option<f64> {
        self.samples_ms.iter().copied().reduce(f64::max)
    }

    pub fn p50_ms(&self) -> Option<f64> {
        if self.samples_ms.is_empty() {
            return None;
        }
        let mut sorted = self.samples_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            Some((sorted[middle - 1] + sorted[middle]) / 2.0)
        } else {
            Some(sorted[middle])
        }
    }

    /// Output tokens per second over all sampled requests, or `None` when the
    /// engine never reported token usage.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let total_ms: f64 = self.samples_ms.iter().sum();
        if !self.reported_tokens || total_ms <= 0.0 {
            return None;
        }
        Some(self.completion_tokens as f64 / (total_ms / 1000.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_summary_has_no_measurements() {
        let summary = BenchSummary::default();
        assert_eq!(summary.count(), 0);
        assert_eq!(summary.mean_ms(), None);
        assert_eq!(summary.min_ms(), None);
        assert_eq!(summary.max_ms(), None);
        assert_eq!(summary.p50_ms(), None);
        assert_eq!(summary.tokens_per_second(), None);
    }

    #[test]
    fn statistics_are_computed_from_samples() {
        let mut summary = BenchSummary::default();
        for (latency, tokens) in [(100.0, Some(10)), (300.0, Some(10)), (200.0, Some(20))] {
            summary.record(latency, tokens);
        }
        assert_eq!(summary.count(), 3);
        assert_eq!(summary.mean_ms(), Some(200.0));
        assert_eq!(summary.min_ms(), Some(100.0));
        assert_eq!(summary.max_ms(), Some(300.0));
        assert_eq!(summary.p50_ms(), Some(200.0));
        assert_eq!(summary.completion_tokens(), 40);
        // 40 tokens over 0.6 s
        let tps = summary.tokens_per_second().unwrap();
        assert!((tps - 66.666_666_7).abs() < 0.001, "got {tps}");
    }

    #[test]
    fn even_sample_counts_average_the_middle_pair() {
        let mut summary = BenchSummary::default();
        summary.record(10.0, None);
        summary.record(30.0, None);
        assert_eq!(summary.p50_ms(), Some(20.0));
        assert_eq!(summary.tokens_per_second(), None);
    }

    #[test]
    fn missing_token_usage_stays_unmeasured() {
        let mut summary = BenchSummary::default();
        summary.record(50.0, None);
        assert_eq!(summary.tokens_per_second(), None);
    }
}
