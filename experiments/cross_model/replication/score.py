from .. import score
from .run import ROOT, manifest, tasks

if __name__ == "__main__":
    score.ROOT, score.manifest, score.tasks = ROOT, manifest, tasks
    score.main()
