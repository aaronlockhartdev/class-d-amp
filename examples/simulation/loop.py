"""Historical 2023 feedback example, not a measured hardware response."""
from socd.sim import Loop

model = Loop.from_zpk(
    zeros=[-710005.32946, -347919.68829],
    poles=[-2120289.52420, -261982.67514, -183823.52941+123403.88113j, -183823.52941-123403.88113j],
    gain=1.98412698413e10, delay=160e-9,
)

if __name__ == "__main__":
    print(model.solve())
    print(model.characterize())
