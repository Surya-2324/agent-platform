# The box the agent's Python code runs in. Small, pinned, and NOT root.
FROM python:3.12-slim

# Pinned versions = the same behaviour every build (reproducibility)
RUN pip install --no-cache-dir numpy==2.1.3 pandas==2.2.3 matplotlib==3.9.2

# A normal user with no special rights
RUN useradd --create-home --uid 10001 sandbox

# Agg = draw charts to files (no screen); config and cache go to /tmp (the only writable place)
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /work
USER sandbox
CMD ["python"]
