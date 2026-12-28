"""Unity-DC Ncore feedback fit. Not the hardware controller; see docs/putzeys-validation.md."""
import numpy as np

from socd.sim import Loop


def pair(khz, q):
    w = 2*np.pi*1000*khz
    p = w*(-.5/q + 1j*np.sqrt(1 - (.5/q)**2))
    return [p, p.conjugate()]


poles = [*pair(13.58302, 3.59651), *pair(35.8212, 1.83487), -2*np.pi*403358]
zeros = [*pair(65.2122, 3.96020), -2*np.pi*54514.7]
model = Loop.from_zpk(zeros, poles, (np.prod(poles)/np.prod(zeros)).real, delay=172.835e-9)

if __name__ == "__main__":
    print(model.solve())
    print(model.characterize(target_frequency_hz=500e3))
