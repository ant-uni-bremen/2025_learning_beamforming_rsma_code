# from datetime import datetime
# from pathlib import Path
# import gzip
# import pickle
#
# import numpy as np
# import matplotlib.pyplot as plt
#
# from src.config.config import Config
# from src.data.satellite_manager import SatelliteManager
# from src.data.user_manager import UserManager
# from src.models.helpers.get_state import get_state_erroneous_channel_state_information, \
#     get_state_erroneous_phase_aod_steering
# from src.utils.update_sim import update_sim
# from src.utils.format_value import format_value
# from src.utils.progress_printer import progress_printer
# from src.utils.neumann_matrix_inversion_approximation import (
#     neumann_matrix_inversion_approximation,
# )
# from src.data.channel.get_steering_vec import (
#     get_steering_vecs
# )
#
#
#
# def get_regularization_factor(
#     config: Config,
#     precoder_type: str,
# ) -> float:
#     """
#     Compute the regularization factor based on the selected precoder type.
#
#     ZF   -> 0 * mmse_scale + inversion_constant_lambda
#     MMSE -> 1 * mmse_scale + inversion_constant_lambda
#     MRT  -> 10 * mmse_scale + inversion_constant_lambda
#     """
#     mmse_scale = config.noise_power_watt * (
#         config.user_nr / config.power_constraint_watt
#     )
#
#     precoder_type = precoder_type.upper()
#
#     if precoder_type == 'ZF':
#         regularization_factor = 0.0 * mmse_scale
#     elif precoder_type == 'MMSE':
#         regularization_factor = 1.0 * mmse_scale
#     elif precoder_type == 'MRT':
#         regularization_factor = 10.0 * mmse_scale
#     else:
#         raise ValueError(
#             f"Unknown precoder_type '{precoder_type}'. "
#             f"Choose one of: 'ZF', 'MMSE', 'MRT'."
#         )
#     # regularization_factor += inversion_constant_lambda
#     return regularization_factor
#
#
# def test_neumann_inversion_order_sweep(
#     order_sweep_range: np.ndarray,
#     monte_carlo_iterations: int,
#     precoder_type: str,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """
#     Sweep over the Neumann approximation order and evaluate the relative residual
#
#         ||I - A A_approx^{-1}||_F / ||I||_F
#
#     where
#
#         A = H^H H + lambda I
#
#     and lambda depends on the chosen precoder type.
#
#     Parameters
#     ----------
#     order_sweep_range : np.ndarray
#         Array of Neumann approximation orders to test.
#     monte_carlo_iterations : int
#         Number of Monte-Carlo realizations per order.
#     precoder_type : str
#         One of 'ZF', 'MMSE', 'MRT'.
#     inversion_constant_lambda : float
#         Constant regularization added in all cases.
#
#     Returns
#     -------
#     mean_errors : np.ndarray
#         Mean relative residual per order.
#     std_errors : np.ndarray
#         Standard deviation of the relative residual per order.
#     """
#
#     config = Config()
#     satellite_manager = SatelliteManager(config)
#     user_manager = UserManager(config)
#
#     update_sim(config, satellite_manager, user_manager)
#
#     regularization_factor = get_regularization_factor(
#         config=config,
#         precoder_type=precoder_type,
#     )
#
#     mean_errors = np.zeros(len(order_sweep_range))
#     std_errors = np.zeros(len(order_sweep_range))
#
#     start = datetime.now()
#
#     for order_idx, order in enumerate(order_sweep_range):
#         order_errors = np.zeros(monte_carlo_iterations)
#
#         for iteration in range(monte_carlo_iterations):
#             update_sim(config, satellite_manager, user_manager)
#
#             if config.config_learner.get_state == get_state_erroneous_channel_state_information:
#                     channel_matrix = satellite_manager.erroneous_channel_state_information
#                     sat_tot_ant_nr = channel_matrix.shape[1]
#
#                     matrix = (
#                             channel_matrix.conj().T @ channel_matrix
#                             + regularization_factor
#                             * np.eye(
#                         sat_tot_ant_nr,
#                         dtype=channel_matrix.dtype,
#                     )
#                     )
#             elif config.config_learner.get_state == get_state_erroneous_phase_aod_steering:
#                 phase_aod_steering_to_users = satellite_manager.erroneous_phase_aod_steering_to_users
#                 steering_vectors = get_steering_vecs(satellite_manager, phase_aod_steering_to_users)
#
#                 sat_tot_ant_nr = steering_vectors.shape[1]
#
#                 if precoder_type=='ZF':
#                     matrix = (
#                         steering_vectors.conj().T @ steering_vectors
#                         + (regularization_factor+1e-14) / config.path_loss_basic
#                         * np.eye(
#                             sat_tot_ant_nr,
#                             dtype=steering_vectors.dtype,
#                         )
#                     )
#                 else:
#                     matrix = (
#                         steering_vectors.conj().T @ steering_vectors
#                         + (regularization_factor) / config.path_loss_basic
#                         * np.eye(
#                             sat_tot_ant_nr,
#                             dtype=steering_vectors.dtype,
#                         )
#                     )
#
#             else:
#                 raise ValueError(
#                     f"Invalid state function provided: {config.config_learner.get_state}. "
#                     f"Expected one of: "
#                     f"{get_state_erroneous_channel_state_information.__name__}, "
#                     f"{get_state_erroneous_phase_aod_steering.__name__}."
#                 )
#
#
#
#             inv_matrix_estimation = neumann_matrix_inversion_approximation(
#                 matrix=matrix,
#                 order=int(order),
#             )
#
#             identity = np.eye(matrix.shape[0], dtype=matrix.dtype)
#             residual = identity - matrix @ inv_matrix_estimation
#             relative_residual = (
#                 np.linalg.norm(residual, ord='fro')
#                 / np.linalg.norm(identity, ord='fro')
#             )
#
#             order_errors[iteration] = relative_residual
#
#         mean_errors[order_idx] = np.mean(order_errors)
#         std_errors[order_idx] = np.std(order_errors)
#
#         progress_printer(
#             progress=(order_idx + 1) / len(order_sweep_range),
#             real_time_start=start,
#         )
#
#     return mean_errors, std_errors
#
#
# if __name__ == '__main__':
#     config = Config()
#
#     order_sweep_range = np.arange(0, 41, 1)
#     monte_carlo_iterations = 1000
#
#     precoder_type = 'ZF'   # choose from 'ZF', 'MMSE', 'MRT'
#
#
#     regularization_factor = get_regularization_factor(
#         config=config,
#         precoder_type=precoder_type,
#     )
#
#     mean_errors, std_errors = test_neumann_inversion_order_sweep(
#         order_sweep_range=order_sweep_range,
#         monte_carlo_iterations=monte_carlo_iterations,
#         precoder_type=precoder_type,
#     )
#
#     # save
#     results_path = Path(config.output_metrics_path, 'inversion_order')
#     results_path.mkdir(parents=True, exist_ok=True)
#
#     name = (
#         f'{config.sat_nr}sat_'
#         f'{config.sat_tot_ant_nr}ant_'
#         f'{precoder_type}_'
#         f'orders_{format_value(order_sweep_range[0])}-{format_value(order_sweep_range[-1])}_'
#         f'mc_{monte_carlo_iterations}_'
#         f'lambda_{format_value(regularization_factor)}.gzip'
#     )
#
#     with gzip.open(Path(results_path, name), 'wb') as file:
#         pickle.dump(
#             {
#                 'order_sweep_range': order_sweep_range,
#                 'mean_errors': mean_errors,
#                 'std_errors': std_errors,
#                 'monte_carlo_iterations': monte_carlo_iterations,
#                 'precoder_type': precoder_type,
#                 'inversion_constant_lambda': inversion_constant_lambda,
#                 'regularization_factor': regularization_factor,
#             },
#             file=file,
#         )
#
#     # plot
#     fig, ax = plt.subplots()
#
#     ax.plot(
#         order_sweep_range,
#         mean_errors,
#         marker='o',
#         color= 'black',
#         label='Mean relative residual',
#     )
#     ax.fill_between(
#         order_sweep_range,
#         mean_errors - std_errors,
#         mean_errors + std_errors,
#         color='black',
#         alpha=0.2,
#         label='±1 std',
#     )
#
#     ax.set_xlabel('Neumann Approximation Order')
#     ax.set_ylabel(r'Relative residual $\|I - A\hat{A}^{-1}\|_F / \|I\|_F$')
#     # ax.set_title(
#     #     f'Neumann inversion error vs. order ({precoder_type}, '
#     #     f'lambda={regularization_factor:.3e})'
#     # )
#     ax.grid(True, alpha=0.3)
#     ax.legend()
#
#     fig.tight_layout()
#     plt.show()

from datetime import datetime
from pathlib import Path
import gzip
import pickle

import numpy as np
import matplotlib.pyplot as plt

from src.config.config import Config
from src.data.satellite_manager import SatelliteManager
from src.data.user_manager import UserManager
from src.models.helpers.get_state import (
    get_state_erroneous_channel_state_information,
    get_state_erroneous_phase_aod_steering,
)
from src.utils.update_sim import update_sim
from src.utils.format_value import format_value
from src.utils.progress_printer import progress_printer
from src.utils.neumann_matrix_inversion_approximation import (
    neumann_matrix_inversion_approximation,
)
from src.data.channel.get_steering_vec import get_steering_vecs


def get_regularization_factor(
    config: Config,
    precoder_type: str,
) -> float:
    """
    Compute the regularization factor based on the selected precoder type.

    ZF   -> 0 * mmse_scale
    MMSE -> 1 * mmse_scale
    MRT  -> 10 * mmse_scale
    """
    mmse_scale = config.noise_power_watt * (
        config.user_nr / config.power_constraint_watt
    )

    precoder_type = precoder_type.upper()

    if precoder_type == 'ZF':
        regularization_factor = 0.0 * mmse_scale
    elif precoder_type == 'MMSE':
        regularization_factor = 1.0 * mmse_scale
    elif precoder_type == 'MRT':
        regularization_factor = 10.0 * mmse_scale
    else:
        raise ValueError(
            f"Unknown precoder_type '{precoder_type}'. "
            f"Choose one of: 'ZF', 'MMSE', 'MRT'."
        )

    return regularization_factor


def test_neumann_inversion_order_sweep(
    order_sweep_range: np.ndarray,
    monte_carlo_iterations: int,
    precoder_type: str,
    numerical_eps: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sweep over the Neumann approximation order and evaluate the relative residual

        ||I - A A_approx^{-1}||_F / ||I||_F

    where

        A = H^H H + lambda I

    and lambda depends on the chosen precoder type.
    """

    config = Config()
    satellite_manager = SatelliteManager(config)
    user_manager = UserManager(config)

    update_sim(config, satellite_manager, user_manager)

    regularization_factor = get_regularization_factor(
        config=config,
        precoder_type=precoder_type,
    )

    mean_errors = np.zeros(len(order_sweep_range))
    std_errors = np.zeros(len(order_sweep_range))

    start = datetime.now()

    for order_idx, order in enumerate(order_sweep_range):
        order_errors = np.zeros(monte_carlo_iterations)

        for iteration in range(monte_carlo_iterations):
            update_sim(config, satellite_manager, user_manager)

            if config.config_learner.get_state == get_state_erroneous_channel_state_information:
                channel_matrix = satellite_manager.erroneous_channel_state_information
                sat_tot_ant_nr = channel_matrix.shape[1]

                # ZF has lambda=0 -> numerically singular without small epsilon
                eps = numerical_eps if precoder_type.upper() == 'ZF' else 0.0

                matrix = (
                    channel_matrix.conj().T @ channel_matrix
                    + (regularization_factor + eps)
                    * np.eye(sat_tot_ant_nr, dtype=channel_matrix.dtype)
                )

            elif config.config_learner.get_state == get_state_erroneous_phase_aod_steering:
                phase_aod_steering_to_users = satellite_manager.erroneous_phase_aod_steering_to_users
                steering_vectors = get_steering_vecs(satellite_manager, phase_aod_steering_to_users)

                sat_tot_ant_nr = steering_vectors.shape[1]

                # ZF has lambda=0 -> numerically singular without small epsilon
                eps = numerical_eps if precoder_type.upper() == 'ZF' else 0.0

                matrix = (
                    steering_vectors.conj().T @ steering_vectors
                    + (regularization_factor + eps) / config.path_loss_basic
                    * np.eye(sat_tot_ant_nr, dtype=steering_vectors.dtype)
                )

            else:
                raise ValueError(
                    f"Invalid state function provided: {config.config_learner.get_state}. "
                    f"Expected one of: "
                    f"{get_state_erroneous_channel_state_information.__name__}, "
                    f"{get_state_erroneous_phase_aod_steering.__name__}."
                )

            inv_matrix_estimation = neumann_matrix_inversion_approximation(
                matrix=matrix,
                order=int(order),
            )

            identity = np.eye(matrix.shape[0], dtype=matrix.dtype)
            residual = identity - matrix @ inv_matrix_estimation
            relative_residual = (
                np.linalg.norm(residual, ord='fro')
                / np.linalg.norm(identity, ord='fro')
            )

            order_errors[iteration] = relative_residual

        mean_errors[order_idx] = np.mean(order_errors)
        std_errors[order_idx] = np.std(order_errors)

        progress_printer(
            progress=(order_idx + 1) / len(order_sweep_range),
            real_time_start=start,
        )

    return mean_errors, std_errors


if __name__ == '__main__':
    config = Config()

    order_sweep_range = np.arange(1, 101, 1)
    monte_carlo_iterations = 1000

    precoder_types = ['ZF', 'MMSE', 'MRT']
    colors = {'ZF': 'tab:blue', 'MMSE': 'tab:orange', 'MRT': 'tab:green'}

    results = {}

    for precoder_type in precoder_types:
        print(f'\n=== Running sweep for precoder: {precoder_type} ===')

        regularization_factor = get_regularization_factor(
            config=config,
            precoder_type=precoder_type,
        )

        mean_errors, std_errors = test_neumann_inversion_order_sweep(
            order_sweep_range=order_sweep_range,
            monte_carlo_iterations=monte_carlo_iterations,
            precoder_type=precoder_type,
        )

        results[precoder_type] = {
            'mean_errors': mean_errors,
            'std_errors': std_errors,
            'regularization_factor': regularization_factor,
        }

    # --- save ---
    results_path = Path(config.output_metrics_path, 'inversion_order')
    results_path.mkdir(parents=True, exist_ok=True)

    name = (
        f'{config.sat_nr}sat_'
        f'{config.sat_tot_ant_nr}ant_'
        f'ZF-MMSE-MRT_'
        f'orders_{format_value(order_sweep_range[0])}-{format_value(order_sweep_range[-1])}_'
        f'mc_{monte_carlo_iterations}.gzip'
    )

    with gzip.open(Path(results_path, name), 'wb') as file:
        pickle.dump(
            {
                'order_sweep_range': order_sweep_range,
                'monte_carlo_iterations': monte_carlo_iterations,
                'results': results,
            },
            file=file,
        )
    #
    # # --- plot ---
    # fig, ax = plt.subplots()
    #
    # for precoder_type in precoder_types:
    #     mean_errors = results[precoder_type]['mean_errors']
    #     std_errors = results[precoder_type]['std_errors']
    #     color = colors[precoder_type]
    #
    #     ax.plot(
    #         order_sweep_range,
    #         mean_errors,
    #         marker='x',
    #         color=color,
    #         label=f'{precoder_type} (mean)',
    #     )
    #     # ax.fill_between(
    #     #     order_sweep_range,
    #     #     mean_errors - std_errors,
    #     #     mean_errors + std_errors,
    #     #     color=color,
    #     #     alpha=0.2,
    #     #     label=f'{precoder_type} ±1 std',
    #     #)
    #
    # ax.set_xlabel('Neumann Approximation Order')
    # ax.set_ylabel(r'Relative residual $\|I - A\hat{A}^{-1}\|_F / \|I\|_F$')
    # # ax.set_yscale('log')  # meist hilfreich, da Fehler über Größenordnungen fällt
    # ax.grid(True, alpha=0.3)
    # ax.legend()
    #
    # fig.tight_layout()
    # plt.show()

    fig, ax = plt.subplots()

    for precoder_type in precoder_types:
        mean_errors = results[precoder_type]['mean_errors']
        std_errors = results[precoder_type]['std_errors']
        color = colors[precoder_type]

        ax.plot(
            order_sweep_range,
            mean_errors,
            marker='o',
            markersize=3,
            color=color,
            label=f'{precoder_type}',
        )
        ax.fill_between(
            order_sweep_range,
            mean_errors - std_errors,
            mean_errors + std_errors,
            color=color,
            alpha=0.2,
        )

    ax.set_xscale('symlog', linthresh=1)  # erlaubt 0, komprimiert große Werte
    ax.set_xticks([ 1, 2, 5, 10, 20, 50, 100])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())  # keine 10^x Notation

    ax.set_xlabel('Neumann Approximation Order')
    ax.set_ylabel(r'Relative residual $\|I - A\hat{A}^{-1}\|_F / \|I\|_F$')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()