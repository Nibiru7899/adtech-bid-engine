# ADR-0009: No cloud deployment for this project

**Status:** accepted.

**Context.** A sub-20 ms bidder needs always-on compute and a cache; that costs money and adds no learning over Docker.

**Decision.** Everything runs locally in Docker Compose (api, redis, mlflow). Cost: zero.

**Consequences.** Other portfolio projects show AWS where it is the right tool. Knowing when not to use the cloud is part of the point.
