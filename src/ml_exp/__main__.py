"""Run the sequential and parallel RNN benchmark."""

from .pararnn_impl.parallel_bench import solver_bench


def main():
    solver_bench()


if __name__ == "__main__":
    main()
