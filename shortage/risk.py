"""scikit-learn late-delivery model. Trained on historical deliveries from a separate seed; its predicted
late probability is the haircut applied to planned supply. The 'true' probabilities used to draw late
deliveries are never given to it."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from shortage.sim import make_scenario, late_prob


def train(rng, n_scenarios=200):
    X, y = [], []
    for _ in range(n_scenarios):
        scn = make_scenario(rng)
        for comp in scn["comps"]:
            for d in comp["deliveries"]:
                X.append(d["feats"])
                y.append(int(d["late"]))
    model = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.1, random_state=0)
    model.fit(np.array(X), np.array(y))
    return model


def p_hat_fn(model, scn):
    feats = [d["feats"] for comp in scn["comps"] for d in comp["deliveries"]]
    probs = model.predict_proba(np.array(feats))[:, 1]
    lookup, k = {}, 0
    for c, comp in enumerate(scn["comps"]):
        for j in range(len(comp["deliveries"])):
            lookup[(c, j)] = float(probs[k])
            k += 1
    return lambda c, j: lookup[(c, j)]
