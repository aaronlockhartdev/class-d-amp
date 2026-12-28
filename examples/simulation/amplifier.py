"""Single-pole driven model: error = x - reference, measured output = x."""
from socd.sim import Amplifier

model = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)

if __name__ == "__main__":
    print(model.loop.solve())
    tone = model.distortion(1000, input_amplitude=.25)
    print(f"Simulated output THD: {tone.thd_db:.2f} dB")
