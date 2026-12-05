from cnn_chapter.data.split import stratified_split


def test_stratified_split_preserves_each_class_and_is_deterministic():
    records = [{"payload": {"label": label}} for label in [0] * 10 + [1] * 20]
    train_a, val_a = stratified_split(records, validation_ratio=0.2, seed=7)
    train_b, val_b = stratified_split(records, validation_ratio=0.2, seed=7)
    assert train_a == train_b
    assert val_a == val_b
    assert len(val_a) == 6
    assert {records[i]["payload"]["label"] for i in val_a} == {0, 1}
