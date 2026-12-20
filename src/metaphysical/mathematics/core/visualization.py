import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import replace
from typing import List
from .simulation import MetaphysicalSimulator, MetaphysicalState


class MetaphysicalVisualizer:
    """Render deterministic views of the classical MetaphysicalSimulator output."""

    def __init__(self, simulator: MetaphysicalSimulator):
        self.simulator = simulator
        self.history = simulator.history
        if not self.history:
            raise ValueError("No simulation results available. Run simulator.solve() first.")
        self.time = np.asarray([state.time for state in self.history], dtype=float)
        self.T = np.asarray([state.transcendence for state in self.history], dtype=float)
        self.L = np.asarray([state.love for state in self.history], dtype=float)
        self.S = np.asarray([state.synchronicity for state in self.history], dtype=float)
        self.U = np.asarray([state.unity for state in self.history], dtype=float)

    def plot_time_evolution(self) -> plt.Figure:
        fig, axes = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
        dimensions = (
            (self.T, "Transcendence"),
            (self.L, "Unconditional Love"),
            (self.S, "Synchronicity"),
            (self.U, "Unity Energy"),
        )
        for axis, (data, label) in zip(axes, dimensions):
            axis.plot(self.time, data, linewidth=2, alpha=0.8)
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.2)
        axes[-1].set_xlabel("Spiritual Time")
        fig.suptitle("Classical Metaphysical State Evolution")
        fig.tight_layout()
        return fig

    def plot_3d_phase_portrait(self) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(
            x=self.T, y=self.L, z=self.S, mode="lines",
            line=dict(color="blue", width=2), name="State trajectory"
        ))
        if len(self.time) > 1:
            dt = np.diff(self.time)
            dT = np.divide(np.diff(self.T), dt, out=np.zeros_like(dt), where=dt != 0)
            dL = np.divide(np.diff(self.L), dt, out=np.zeros_like(dt), where=dt != 0)
            dS = np.divide(np.diff(self.S), dt, out=np.zeros_like(dt), where=dt != 0)
            sample = np.arange(0, len(dt), 10, dtype=int)
            fig.add_trace(go.Cone(
                x=self.T[sample], y=self.L[sample], z=self.S[sample],
                u=dT[sample], v=dL[sample], w=dS[sample],
                sizemode="absolute", sizeref=0.1, showscale=False,
                name="State derivative"
            ))
        else:
            fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", name="State derivative"))
        fig.update_layout(
            scene=dict(
                xaxis_title="Transcendence",
                yaxis_title="Love",
                zaxis_title="Synchronicity",
            ),
            title="3D State-Space Portrait",
        )
        return fig

    def plot_correlation_matrix(self) -> plt.Figure:
        matrix = np.corrcoef(np.vstack((self.T, self.L, self.S, self.U)))
        fig, axis = plt.subplots(figsize=(6, 5))
        image = axis.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
        labels = ("Transcendence", "Love", "Synchronicity", "Unity")
        axis.set_xticks(range(4), labels=labels, rotation=25, ha="right")
        axis.set_yticks(range(4), labels=labels)
        axis.set_title("State Variable Correlation")
        fig.colorbar(image, ax=axis)
        fig.tight_layout()
        return fig

    def plot_phase_space_density(self) -> go.Figure:
        ranges = [
            np.linspace(float(np.min(values)), float(np.max(values)) + 1e-9, 12)
            for values in (self.T, self.L, self.S)
        ]
        x, y, z = np.meshgrid(*ranges, indexing="ij")
        density = np.exp(-((x - np.mean(self.T)) ** 2
                           + (y - np.mean(self.L)) ** 2
                           + (z - np.mean(self.S)) ** 2))
        fig = go.Figure(data=go.Isosurface(
            x=x.ravel(), y=y.ravel(), z=z.ravel(), value=density.ravel(),
            isomin=float(np.min(density)), isomax=float(np.max(density)),
            surface_count=3, caps=dict(x_show=False, y_show=False, z_show=False),
            name="State density",
        ))
        fig.update_layout(title="Phase-Space Density")
        return fig

    def plot_energy_landscape(self) -> go.Figure:
        t_grid = np.linspace(float(np.min(self.T)), float(np.max(self.T)) + 1e-9, 30)
        l_grid = np.linspace(float(np.min(self.L)), float(np.max(self.L)) + 1e-9, 30)
        t_mesh, l_mesh = np.meshgrid(t_grid, l_grid)
        energy = 0.5 * (t_mesh ** 2 + l_mesh ** 2)
        fig = go.Figure()
        fig.add_trace(go.Surface(x=t_mesh, y=l_mesh, z=energy, name="Illustrative energy surface"))
        fig.add_trace(go.Scatter3d(
            x=self.T, y=self.L, z=self.U, mode="lines",
            line=dict(color="red", width=3), name="State trajectory"
        ))
        fig.update_layout(
            scene=dict(xaxis_title="Transcendence", yaxis_title="Love", zaxis_title="Unity"),
            title="Illustrative Energy Landscape",
        )
        return fig

    def plot_validation(self) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.ravel()
        axes[0].plot(self.time, self.T)
        axes[0].set(xlabel="Time", ylabel="Transcendence", title="Transcendence over time")
        axes[1].plot(self.time, self.L)
        axes[1].set(xlabel="Time", ylabel="Love", title="Love over time")
        axes[2].plot(self.time, self.S)
        axes[2].set(xlabel="Time", ylabel="Synchronicity", title="Synchronicity over time")
        axes[3].scatter(self.U, self.U[::-1], c=self.time)
        axes[3].set(xlabel="Unity", ylabel="Reversed unity", title="Temporal symmetry")
        for axis in axes:
            axis.grid(True, alpha=0.2)
        fig.tight_layout()
        return fig

    def plot_parameter_sensitivity(self, param_name: str, values: List[float]) -> plt.Figure:
        if not hasattr(self.simulator.params, param_name):
            raise ValueError("Unknown model parameter: " + param_name)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.ravel()
        dimensions = ("transcendence", "love", "synchronicity", "unity")
        for value in values:
            params = replace(self.simulator.params, **{param_name: value})
            changed = MetaphysicalSimulator(params)
            changed.solve(self.history[0])
            series = [
                np.asarray([state.transcendence for state in changed.history]),
                np.asarray([state.love for state in changed.history]),
                np.asarray([state.synchronicity for state in changed.history]),
                np.asarray([state.unity for state in changed.history]),
            ]
            for axis, data, label in zip(axes, series, dimensions):
                axis.plot(self.time, data, label=f"{param_name}={value:g}")
                axis.set(xlabel="Time", ylabel=label.title(), title=label.title())
        for axis in axes:
            axis.grid(True, alpha=0.2)
            axis.legend()
        fig.tight_layout()
        return fig

    def plot_metrics(self) -> go.Figure:
        metrics = self.simulator.calculate_metrics()
        fig = go.Figure(data=go.Pie(
            labels=list(metrics.keys()), values=list(metrics.values()), hole=0.4
        ))
        fig.update_layout(title="Model Metrics")
        return fig

    def calculate_lyapunov(self):
        if len(self.time) < 2:
            return 0.0, np.asarray([])
        dt = np.diff(self.time)
        state = np.vstack((self.T, self.L, self.S, self.U))
        derivatives = np.diff(state, axis=1) / dt.reshape(1, -1)
        eigenvalues = np.linalg.eigvals(derivatives)
        return float(np.max(np.real(eigenvalues))), eigenvalues

    def show_all(self) -> None:
        self.plot_time_evolution()
        plt.show()
        self.plot_3d_phase_portrait().show()
        self.plot_phase_space_density().show()
        self.plot_validation()
        plt.show()


if __name__ == "__main__":
    from .simulation import MetaphysicalParameters
    params = MetaphysicalParameters(alpha=0.85, lambda_=1.6)
    simulator = MetaphysicalSimulator(params)
    initial_state = MetaphysicalState(
        transcendence=0.1, love=0.1, synchronicity=0.1, unity=0.1, time=0
    )
    simulator.solve(initial_state)
    visualizer = MetaphysicalVisualizer(simulator)
    visualizer.show_all()
