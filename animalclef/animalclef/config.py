"""All constants in one place. Nothing else in the package hard-codes these."""

SEED = 42

SPECIES = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards"]
VAL_SPECIES = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]   # species with train labels

# input size per global model (images are squashed to a square, see journal Experiment 8)
MODELS = {"megadescriptor": 384, "miewid": 512}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# validation subsets of TRAIN used in Experiments 1-2 (max images, max images per identity)
VAL_MAX_IMGS = {"LynxID2025": 1500, "SalamanderID2025": 1400, "SeaTurtleID2022": 1500}
VAL_MAX_PER_ID = {"LynxID2025": 15, "SalamanderID2025": 12, "SeaTurtleID2022": 10}

# per-identity cap used for the 'train_cap{N}' tag (only turtle is capped)
TRAIN_CAP_PER_ID = {"SeaTurtleID2022": 15}

# orientation conflicts: pairs of different non-negative groups are never merged
ORIENT_MAP = {
    "LynxID2025": {"left": 0, "right": 1},
    "SalamanderID2025": {"top": 0, "right": 1},
}
PENALTY = 2.0   # added distance for conflicting orientations (above any threshold)

# LightGlue (ALIKED) settings used so far
LG_MAX_KEYPOINTS = 1024
LG_MAX_SIDE = 1024
LG_RANSAC_PX = 3.0
LG_TOPK = 15            # candidate pairs per image
LG_LIZARD_CROP = (0.70, 0.90)   # (height, width) fraction kept, from the finalists' papers

# metric facts (from the organisers' overview paper): ARI per dataset, then the mean
METRIC = "mean of per-dataset ARI"
