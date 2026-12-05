from data_pipeline.acquisition.handle import DatasetHandle
from data_pipeline.inspection.modality_inspectors import (
    ImageDatasetInspector,
    TextDatasetInspector,
    TimeSeriesDatasetInspector,
)


class TextDS:
    class LabelFeature:
        names = ["neg", "pos"]
    features = {"text": "string", "label": LabelFeature()}
    def __init__(self):
        self.rows = [
            {"text": "good film", "label": 1},
            {"text": "bad film", "label": 0},
            {"text": "good film", "label": 1},
        ]
    def __len__(self): return len(self.rows)
    def __iter__(self): return iter(self.rows)


class TimeDS:
    def __init__(self):
        self.rows = [
            {"date": "2020-01-01 00:00:00", "temp": 1.0, "humidity": 30.0},
            {"date": "2020-01-01 01:00:00", "temp": 2.0, "humidity": 31.0},
            {"date": "2020-01-01 02:00:00", "temp": 3.0, "humidity": 32.0},
        ]
    def __len__(self): return len(self.rows)
    def __iter__(self): return iter(self.rows)


def test_text_inspector_outputs_profile_and_visualization(tmp_path):
    handle = DatasetHandle("test/text", {"train": TextDS()}, False, {})
    report = TextDatasetInspector().inspect(handle, output_dir=tmp_path)
    assert report["splits"]["train"]["scanned_rows"] == 3
    assert report["splits"]["train"]["exact_normalized_duplicate_excess"] == 1
    assert (tmp_path / "text_inspection.html").exists()


def test_timeseries_inspector_outputs_time_and_correlation_plots(tmp_path):
    handle = DatasetHandle("test/series", {"train": TimeDS()}, False, {})
    report = TimeSeriesDatasetInspector().inspect(handle, output_dir=tmp_path)
    assert report["splits"]["train"]["scanned_rows"] == 3
    assert report["splits"]["train"]["duplicate_timestamps"] == 0
    assert (tmp_path / "train_time_series.png").exists()
    assert (tmp_path / "train_correlation.png").exists()


def test_negative_class_label_is_unlabeled():
    from data_pipeline.inspection.modality_inspectors import _label_name
    class Feature:
        names = ["neg", "pos"]
    class Dataset:
        features = {"label": Feature()}
    assert _label_name(Dataset(), -1) == "unlabeled"
    assert _label_name(Dataset(), 0) == "neg"
    assert _label_name(Dataset(), 1) == "pos"


def test_random_sampling_is_reproducible():
    from data_pipeline.inspection.modality_inspectors import _sample_rows
    class Selectable:
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, key):
            if isinstance(key, str):
                return [row[key] for row in self.rows]
            return self.rows[key]
        def select(self, indices):
            return Selectable([self.rows[i] for i in indices])
        def __iter__(self):
            return iter(self.rows)
    dataset = Selectable([{"label": i % 2, "text": str(i)} for i in range(100)])
    first = list(_sample_rows(dataset, max_rows=10, strategy="random", seed=7))
    second = list(_sample_rows(dataset, max_rows=10, strategy="random", seed=7))
    assert first == second
    assert len(first) == 10


def test_stratified_sampling_preserves_class_proportions():
    from data_pipeline.inspection.modality_inspectors import _sample_rows
    class Selectable:
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, key):
            if isinstance(key, str):
                return [row[key] for row in self.rows]
            return self.rows[key]
        def select(self, indices):
            return Selectable([self.rows[i] for i in indices])
        def __iter__(self):
            return iter(self.rows)
    rows = [{"label": 0} for _ in range(80)] + [{"label": 1} for _ in range(20)]
    sampled = list(_sample_rows(Selectable(rows), max_rows=20, strategy="stratified", seed=1))
    counts = {label: sum(row["label"] == label for row in sampled) for label in (0, 1)}
    assert counts == {0: 16, 1: 4}



def test_timeseries_detects_missing_timestamp_slots(tmp_path):
    class GappedTimeDS:
        def __init__(self):
            self.rows = [
                {"date": "2020-01-01 00:00:00", "value": 1.0},
                {"date": "2020-01-01 01:00:00", "value": 2.0},
                {"date": "2020-01-01 03:00:00", "value": 3.0},
            ]
        def __len__(self): return len(self.rows)
        def __iter__(self): return iter(self.rows)
    handle = DatasetHandle("test/gapped", {"train": GappedTimeDS()}, False, {})
    report = TimeSeriesDatasetInspector().inspect(handle, output_dir=tmp_path)
    assert report["splits"]["train"]["estimated_missing_time_points"] == 1



def test_text_inspector_separates_sample_and_full_label_counts(tmp_path):
    handle = DatasetHandle("test/text-labels", {"train": TextDS()}, False, {})
    report = TextDatasetInspector().inspect(
        handle, output_dir=tmp_path, max_rows=2,
        sampling_strategy="sequential", full_label_counts=True,
    )
    split = report["splits"]["train"]
    assert split["scanned_rows"] == 2
    assert split["label_counts_sample"] == {"pos": 1, "neg": 1}
    assert split["label_counts_full"] == {"pos": 2, "neg": 1}



class WeatherSentinelDS:
    def __init__(self):
        self.rows = [
            {"date": "2020-01-01 00:00:00", "T (degC)": 1.0, "wv (m/s)": 2.0},
            {"date": "2020-01-01 00:10:00", "T (degC)": 2.0, "wv (m/s)": -9999.0},
            {"date": "2020-01-01 00:30:00", "T (degC)": 3.0, "wv (m/s)": 3.0},
        ]
    def __len__(self): return len(self.rows)
    def __iter__(self): return iter(self.rows)


def test_timeseries_counts_sentinel_without_mutating_raw_values(tmp_path):
    handle = DatasetHandle("test/weather", {"train": WeatherSentinelDS()}, False, {})
    report = TimeSeriesDatasetInspector().inspect(
        handle, output_dir=tmp_path, sentinel_values=[-9999.0],
        variable_groups={"temperature": ["T"], "wind": ["wv"]},
    )
    split = report["splits"]["train"]
    assert split["sentinel_counts_by_column"] == {"wv (m/s)": 1}
    assert split["numeric_summary"]["wv (m/s)"]["min"] == 2.0
    assert split["resolved_variable_groups"] == {
        "temperature": ["T (degC)"], "wind": ["wv (m/s)"]
    }
    assert split["unmatched_variable_group_columns"] == {}
    assert split["sentinel_examples"]["wv (m/s)"][0]["timestamp"] == "2020-01-01 00:10:00"
    assert split["timestamp_anomaly_count"] >= 1
    assert any(
        item["previous_timestamp"] == "2020-01-01T00:10:00"
        and item["current_timestamp"] == "2020-01-01T00:30:00"
        and item["estimated_missing_points"] == 1
        for item in split["timestamp_anomalies"]
    )
    # The original DatasetHandle rows remain untouched.
    assert list(handle.iter_split("train"))[1]["wv (m/s)"] == -9999.0
    assert (tmp_path / "train_timeseries_temperature.png").exists()
    assert (tmp_path / "train_timeseries_wind.png").exists()


def test_timestamp_anomalies_include_duplicate_locations(tmp_path):
    class DuplicateTimeDS:
        def __init__(self):
            self.rows = [
                {"date": "2020-01-01 00:00:00", "value": 1.0},
                {"date": "2020-01-01 01:00:00", "value": 2.0},
                {"date": "2020-01-01 01:00:00", "value": 3.0},
                {"date": "2020-01-01 03:00:00", "value": 4.0},
            ]
        def __len__(self): return len(self.rows)
        def __iter__(self): return iter(self.rows)
    handle = DatasetHandle("test/duplicate-time", {"train": DuplicateTimeDS()}, False, {})
    report = TimeSeriesDatasetInspector().inspect(handle, output_dir=tmp_path)
    split = report["splits"]["train"]
    assert split["duplicate_timestamps"] == 1
    assert split["duplicate_timestamp_details"] == [
        {"timestamp": "2020-01-01T01:00:00"}
    ]
