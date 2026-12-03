from src.pipeline.error_taxonomy import classify


def test_buckets():
    frames = {"f1": (None, [("pothole", (0.40, 0.70, 0.50, 0.80)), ("patch", (0.10, 0.60, 0.30, 0.90)),
                            ("pothole", (0.80, 0.90, 0.82, 0.91))])}
    preds = {"f1": [("pothole", 0.9, (0.41, 0.71, 0.49, 0.79)),      # correct
                    ("pothole", 0.5, (0.12, 0.65, 0.25, 0.85)),      # on the labelled patch
                    ("pothole", 0.4, (0.60, 0.10, 0.70, 0.20)),      # above the road
                    ("pothole", 0.3, (0.60, 0.60, 0.70, 0.70)),      # on the road, nothing labelled
                    ("pothole", 0.1, (0.0, 0.0, 0.1, 0.1)),          # below the confidence threshold: ignored
                    ("crack", 0.9, (0.80, 0.90, 0.82, 0.91))]}       # a crack box does not count as finding the pothole
    fa, missed, hits = classify(preds, frames, conf=0.25)
    assert len(hits) == 1
    assert [x["auto_bucket"].split(":")[0] for x in fa] == ["on labelled patch", "CHECK", "CHECK"]
    assert "above" in fa[1]["auto_bucket"] and "on road" in fa[2]["auto_bucket"]
    assert len(missed) == 1 and missed[0]["auto_bucket"] == "small / distant"
