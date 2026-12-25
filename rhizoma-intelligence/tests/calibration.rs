//! Confidence calibration and ECE (audited `metamemory` statistics).

use rhizoma_intelligence::{
    CalibrationObservation, IntelligenceError, calibrate_confidence, calibration_report,
    expected_calibration_error, reliability_bins,
};

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn obs(confidence: f64, correct: bool) -> CalibrationObservation {
    CalibrationObservation::new(confidence, correct).expect("valid observation")
}

#[test]
fn ece_is_the_count_weighted_gap_over_the_non_empty_bins() {
    // (0.9, true) x2 -> bin 9, mean 0.9, accuracy 1.0, gap 0.1, weight 2/3
    // (0.2, false)   -> bin 2, mean 0.2, accuracy 0.0, gap 0.2, weight 1/3
    let observations = vec![obs(0.9, true), obs(0.9, true), obs(0.2, false)];
    let ece = expected_calibration_error(&observations, 10).expect("valid observations");
    let expected = (2.0 / 3.0) * 0.1 + (1.0 / 3.0) * 0.2;
    assert!(close(ece, expected), "expected {expected}, got {ece}");
}

#[test]
fn ece_of_a_perfectly_calibrated_set_is_zero() {
    let observations = vec![obs(1.0, true), obs(0.0, false)];
    let ece = expected_calibration_error(&observations, 10).expect("valid observations");
    assert_eq!(ece, 0.0, "confidence equal to accuracy has no gap");
}

#[test]
fn ece_of_no_observations_is_zero_and_the_report_says_so() {
    let observations: Vec<CalibrationObservation> = Vec::new();
    assert_eq!(
        expected_calibration_error(&observations, 10).expect("empty input is not an error"),
        0.0
    );
    let report = calibration_report(&observations, 4).expect("empty report");
    assert_eq!(report.n_bins, 4);
    assert_eq!(report.sample_count, 0);
    assert_eq!(report.ece, 0.0);
    assert_eq!(report.bins.len(), 4);
    for (index, bin) in report.bins.iter().enumerate() {
        assert_eq!(bin.index, index);
        assert_eq!(bin.count, 0, "an empty bin counts zero");
        assert_eq!(bin.mean_confidence, None, "no invented diagnostics");
        assert_eq!(bin.accuracy, None, "no invented diagnostics");
        assert_eq!(bin.gap(), None);
    }
}

#[test]
fn a_zero_bin_count_is_rejected() {
    assert_eq!(
        expected_calibration_error(&[obs(0.5, true)], 0).expect_err("zero bins are refused"),
        IntelligenceError::InvalidBinCount {
            count: 0,
            reason: "bin count must be positive",
        }
    );
    assert!(matches!(
        reliability_bins(&[], 0).expect_err("zero bins are refused"),
        IntelligenceError::InvalidBinCount { count: 0, .. }
    ));
    assert!(matches!(
        calibrate_confidence(0.5, &[], 0).expect_err("zero bins are refused"),
        IntelligenceError::InvalidBinCount { count: 0, .. }
    ));
}

#[test]
fn malformed_observations_name_their_index() {
    for (confidence, reason) in [
        (1.5, "confidence must be finite and within [0, 1]"),
        (-0.1, "confidence must be finite and within [0, 1]"),
        (f64::NAN, "confidence must be finite and within [0, 1]"),
    ] {
        let observations = vec![
            obs(0.5, true),
            CalibrationObservation {
                confidence,
                correct: false,
            },
        ];
        assert_eq!(
            expected_calibration_error(&observations, 10).expect_err("bad confidence is refused"),
            IntelligenceError::InvalidObservation { index: 1, reason }
        );
    }
    assert!(matches!(
        CalibrationObservation::new(f64::INFINITY, true).expect_err("constructor validates"),
        IntelligenceError::InvalidValue {
            name: "confidence",
            ..
        }
    ));
}

#[test]
fn bins_are_equal_width_and_cover_the_confidences() {
    let observations = vec![
        obs(0.0, true),
        obs(0.25, true),
        obs(0.25, false),
        obs(1.0, true),
    ];
    let bins = reliability_bins(&observations, 4).expect("valid observations");
    assert_eq!(bins.len(), 4);
    assert_eq!(
        (bins[0].low, bins[0].high),
        (0.0, 0.25),
        "first bin edge pair"
    );
    assert_eq!(
        (bins[3].low, bins[3].high),
        (0.75, 1.0),
        "last bin edge pair"
    );
    assert_eq!(
        bins[3].count, 1,
        "confidence 1.0 lands in the last bin, not past it"
    );
    assert_eq!(
        bins[1].count, 2,
        "0.25 is the upper edge of bin 0 and opens bin 1"
    );
    assert_eq!(bins[1].mean_confidence, Some(0.25));
    assert_eq!(bins[1].accuracy, Some(0.5));
    assert_eq!(
        bins.iter().map(|bin| bin.count).sum::<usize>(),
        observations.len(),
        "every observation is counted exactly once"
    );
}

#[test]
fn calibrate_confidence_returns_the_bin_accuracy_or_the_raw_value() {
    let observations = vec![
        obs(0.85, true),
        obs(0.82, true),
        obs(0.85, false),
    ];
    let calibrated = calibrate_confidence(0.84, &observations, 10).expect("valid calibration");
    assert!(
        close(calibrated, 2.0 / 3.0),
        "a covered bin maps to its empirical accuracy, got {calibrated}"
    );
    assert_eq!(
        calibrate_confidence(0.15, &observations, 10).expect("valid calibration"),
        0.15,
        "an empty bin leaves the raw confidence unchanged"
    );
    assert_eq!(
        calibrate_confidence(1.0, &observations, 10).expect("valid calibration"),
        1.0,
        "1.0 falls in an empty last bin and stays raw"
    );
}

#[test]
fn calibrate_confidence_rejects_a_malformed_raw_confidence() {
    assert_eq!(
        calibrate_confidence(1.2, &[], 10).expect_err("out of range is refused"),
        IntelligenceError::InvalidValue {
            name: "confidence",
            value: 1.2,
            reason: "confidence must be finite and within [0, 1]",
        }
    );
    assert!(matches!(
        calibrate_confidence(f64::NAN, &[], 10).expect_err("NaN is refused"),
        IntelligenceError::InvalidValue {
            name: "confidence",
            ..
        }
    ));
}

#[test]
fn calibration_is_deterministic() {
    let observations = vec![obs(0.9, false), obs(0.7, true), obs(0.2, false)];
    assert_eq!(
        expected_calibration_error(&observations, 5),
        expected_calibration_error(&observations, 5)
    );
    assert_eq!(
        calibrate_confidence(0.72, &observations, 5),
        calibrate_confidence(0.72, &observations, 5)
    );
    assert_eq!(
        reliability_bins(&observations, 5),
        reliability_bins(&observations, 5)
    );
}
