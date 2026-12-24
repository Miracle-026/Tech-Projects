from wine import load_data, split_features


def test_duplicates_are_removed():
    assert len(load_data(drop_duplicates=False)) == 1599
    assert len(load_data()) == 1359
    assert not load_data().duplicated().any()


def test_no_wine_appears_twice_with_the_same_measurements():
    # Otherwise the same wine could sit in both training and validation data.
    X, _ = split_features(load_data())
    assert not X.duplicated().any()


def test_target_is_not_a_feature():
    X, y = split_features(load_data())
    assert "quality" not in X.columns
    assert y.name == "quality"
