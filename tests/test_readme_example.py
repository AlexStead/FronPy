import numpy as np

import fronpy


def test_readme_electricity_example():
    data = fronpy.dataset("electricity_df.csv", dataframe=True)
    data["lnc"] = np.log(
        (data["cost"] / data["cost"].mean()) / (data["fprice"] / data["fprice"].mean())
    )
    data["q"] = data["output"] / data["output"].mean()
    data["lnw"] = np.log(
        (data["lprice"] / data["lprice"].mean()) / (data["fprice"] / data["fprice"].mean())
    )
    data["lnr"] = np.log(
        (data["cprice"] / data["cprice"].mean()) / (data["fprice"] / data["fprice"].mean())
    )
    frontier = "lnc~np.log(q)+I(np.log(q)**2)+lnw+lnr"

    nexp = fronpy.estimate(data, frontier=frontier, cost=True, model="nexp")
    ng = fronpy.estimate(
        data, frontier=frontier, cost=True, model="ng",
        startingvalues=np.append(nexp.theta, [0]),
    )

    assert nexp.success and ng.success
    assert np.isfinite(ng.lnlikelihood)
    assert "Log-likelihood" in ng.summary()
