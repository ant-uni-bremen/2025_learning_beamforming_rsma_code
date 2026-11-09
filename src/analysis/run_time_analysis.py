
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config.config import Config
from src.data.satellite_manager import SatelliteManager
from src.data.user_manager import UserManager
from src.data.precoder.mmse_precoder import mmse_precoder_normalized
from src.data.precoder.rate_splitting import rate_splitting_no_norm
from src.data.precoder.calc_autocorrelation import calc_autocorrelation
from src.data.precoder.robust_SLNR_precoder import robust_SLNR_precoder_no_norm
from src.models.precoders.learned_precoder import get_learned_precoder_normalized
from src.models.precoders.learned_precoder import get_learned_rsma_power_and_common_part
from src.utils.get_precoding import get_precoding_rsma
from src.data.calc_sum_rate_RSMA import calc_sum_rate_RSMA
from src.data.precoder.regularized_zero_forcing import regularized_zero_forcing_precoder_user_specific_normalized
from src.data.precoder.regularized_zero_forcing import regularized_zero_forcing_precoder_user_specific_normalized_without_inversion
from src.utils.update_sim import update_sim
from src.utils.profiling import start_profiling, end_profiling
from src.utils.load_model import load_model


def main():

    config = Config()

    num_monte_carlo = 1000
    num_precodings_per = 500

    which_precoder = 'h-rsma'  # mmse, slnr, sac
    # model_path= Path(config.trained_models_path, 'RSMA_Journal', '01_mixed_objective_2','full_snap_5.551' )

    # model_path= Path(config.trained_models_path, 'RSMA_Journal', '01_mixed_objective_2', 'full_rsma_snap_5.590')
    model_path= Path(config.trained_models_path, 'RSMA_Journal', '01_mixed_objective_2','power_common_rsma_snap_5.599' )
    if which_precoder == 'mmse':
        def precoder(sat_man):
            w_mmse = mmse_precoder_normalized(channel_matrix=sat_man.erroneous_channel_state_information, **config.mmse_args)
            return w_mmse
    elif which_precoder == 'rsma':
        def precoder(sat_man):
            w_rsma = rate_splitting_no_norm(channel_matrix=sat_man.erroneous_channel_state_information,
                                            noise_power_watt=config.noise_power_watt,
                                            power_constraint_watt=config.power_constraint_watt,
                                            rsma_factor=0.7,
                                            common_part_precoding_style='basic',
                                            )
            return w_rsma

    elif which_precoder == 'rsma-alpha':
        def precoder(sat_man,user_manager):
            rsma_factors = np.arange(0, 1 + 0.1, step=0.1)

            sum_rates = np.zeros(len(rsma_factors))

            for rsma_idx, rsma_factor in enumerate(rsma_factors):
                rsma_precoding_matrix = get_precoding_rsma(
                    config=config,
                    user_manager=user_manager,
                    satellite_manager=sat_man,
                    rsma_factor=rsma_factor,
                    common_part_precoding_style=config.common_part_precoding_style,
                )

                sum_rates[rsma_idx] = calc_sum_rate_RSMA(
                    channel_state=sat_man.channel_state_information,
                    w_precoder=rsma_precoding_matrix,
                    noise_power_watt=config.noise_power_watt
                )

            best_values = np.max(sum_rates, axis=0)
            best_indices = np.argmax(sum_rates, axis=0)
            best_power_factor = rsma_factors[best_indices]

            rsma_precoding_matrix = get_precoding_rsma(
                config=config,
                user_manager=user_manager,
                satellite_manager=sat_man,
                rsma_factor=best_power_factor,
                common_part_precoding_style=config.common_part_precoding_style,
            )

            return rsma_precoding_matrix

    elif which_precoder == 'slnr':
        def precoder(sat_man):
            autocorrelation = calc_autocorrelation(satellite=sat_man.satellites[0], error_model_config=config.config_error_model, error_distribution='uniform')
            w_robust_slnr = robust_SLNR_precoder_no_norm(
                channel_matrix=satellite_manager.erroneous_channel_state_information,
                autocorrelation_matrix=autocorrelation,
                noise_power_watt=config.noise_power_watt,
                power_constraint_watt=config.power_constraint_watt,
            )
            return w_robust_slnr

    elif which_precoder == 'sac':

        model, norm_factors = load_model(model_path)

        def precoder(sat_man):
            state = config.config_learner.get_state(
                config=config,
                user_manager=user_manager,
                satellite_manager=sat_man,
                norm_factors=norm_factors,
                **config.config_learner.get_state_args
            )
            w_learned = get_learned_precoder_normalized(state=state, precoder_network=model, **config.learned_precoder_args)
            return w_learned

    elif which_precoder == 'l-rsma':

        model, norm_factors = load_model(model_path)

        def precoder(sat_man):
            state = config.config_learner.get_state(
                config=config,
                user_manager=user_manager,
                satellite_manager=sat_man,
                norm_factors=norm_factors,
                **config.config_learner.get_state_args
            )
            w_learned = get_learned_precoder_normalized(
                state=state,
                precoder_network=model,
                sat_nr=config.sat_nr,
                sat_ant_nr=config.sat_ant_nr,
                user_nr=config.user_nr + 1,
                power_constraint_watt=config.power_constraint_watt,
            )

            return w_learned

    elif which_precoder == 'h-rsma':

        model, norm_factors = load_model(model_path)

        def precoder(sat_man):

            state = config.config_learner.get_state(
                config=config,
                user_manager=user_manager,
                satellite_manager=sat_man,
                norm_factors=norm_factors,
                **config.config_learner.get_state_args
            )

            num_active_users = len(user_manager.active_user_idx)

            option, power_factors_private_users, common_part_precoding_no_norm = get_learned_rsma_power_and_common_part(
                state=state,
                precoder_network=model,
                user_nr=num_active_users,
                sat_tot_ant_nr=config.sat_tot_ant_nr,
                private_part_precoding_style=config.private_part_precoding_style,
            )

            mmse_scale = config.noise_power_watt * (config.user_nr / config.power_constraint_watt)

            factor_map = np.array([0, 1, 10])
            regularization_factor = factor_map[option] * mmse_scale

            common_part_norm = np.linalg.norm(common_part_precoding_no_norm, ord=2)
            power_common_part = common_part_norm ** 2
            # common_part_precoding = np.sqrt(power_constraint_common_part) * common_part_precoding_no_norm / common_power

            sum_power = (
                    np.sum(power_factors_private_users)
                    + power_common_part
                    + 1e-12
            )

            power_scale = min(1.0, 1.0 / sum_power)

            power_factors_private_users_normalized = (
                    power_factors_private_users
                    * power_scale
                    * config.power_constraint_watt
            )

            power_constraint_common_part = (
                    power_common_part
                    * power_scale
                    * config.power_constraint_watt
            )

            if common_part_norm <= 1e-12:
                common_part_precoding = np.zeros_like(common_part_precoding_no_norm)
            else:
                common_part_precoding = (
                        np.sqrt(power_constraint_common_part)
                        * common_part_precoding_no_norm
                        / common_part_norm
                )

            # Ensuring sum of power of all users is within power_constraint_private_part
            # power_factors_private_users_positive = np.clip(power_factors_private_users, 0, config.power_constraint_watt)
            # sum_power = np.sum(power_factors_private_users_positive) + power_common_part + 1e-12

            # power_scale = min(1, config.power_constraint_watt / sum_power)
            # power_factors_private_users_normalized = power_factors_private_users_positive * power_scale

            # power_constraint_common_part = power_common_part * power_scale
            #
            # if common_part_norm <= 1e-12:
            #     common_part_precoding = np.zeros_like(common_part_precoding_no_norm)
            # else:
            #     common_part_precoding = (
            #             np.sqrt(power_constraint_common_part) * common_part_precoding_no_norm / common_part_norm
            #     )

            power_constraint_private_part = np.sum(power_factors_private_users_normalized)

            eps_power = 1e-4 * config.power_constraint_watt
            active_user_mask = power_factors_private_users_normalized > eps_power

            channel_matrix_private_effective = satellite_manager.erroneous_channel_state_information.copy()
            channel_matrix_private_effective[~active_user_mask, :] = 0.0

            if regularization_factor is not None:

                if not config.matrix_inversion_approximation:

                    private_part_precoding = regularized_zero_forcing_precoder_user_specific_normalized(
                        channel_matrix=channel_matrix_private_effective,
                        regularization_factor=regularization_factor,
                        power_factors_users=power_factors_private_users_normalized,
                    )

                else:
                    private_part_precoding = regularized_zero_forcing_precoder_user_specific_normalized_without_inversion(
                        channel_matrix=channel_matrix_private_effective,
                        regularization_factor=regularization_factor,
                        power_factors_users=power_factors_private_users_normalized,
                        order=config.matrix_inversion_approximation_order,
                    )

            else:

                if config.private_part_precoding_style == 'MRT':

                    private_part_precoding = mrc_precoder_user_specific_normalized(
                        channel_matrix=channel_matrix_private_effective,
                        power_factors_users=power_factors_private_users_normalized,
                    )

                elif config.private_part_precoding_style == 'MMSE':

                    private_part_precoding = mmse_precoder_user_specific_normalized(
                        channel_matrix=channel_matrix_private_effective,
                        noise_power_watt=config.noise_power_watt,
                        power_constraint_watt=power_constraint_private_part,
                        power_factors_users=power_factors_private_users_normalized,
                    )

            w_precoder = np.hstack([common_part_precoding[np.newaxis].T, private_part_precoding])

            power_precoding = np.trace(w_precoder.conj().T @ w_precoder)

            if power_precoding > 1.0001 * config.power_constraint_watt:
                raise ValueError('Warning: The power constraint is not met')

            return w_precoder

    satellite_manager = SatelliteManager(config=config)
    user_manager = UserManager(config=config)

    update_sim(config, satellite_manager, user_manager)

    execution_times = np.empty(num_monte_carlo)
    profiler = start_profiling()
    now = time.process_time()
    for monte_carlo_id in range(num_monte_carlo):

        for iter_id in range(num_precodings_per):
            update_sim(config, satellite_manager, user_manager)
            if which_precoder == 'rsma-alpha':
                w_precoder = precoder(satellite_manager,user_manager)
            else:
                w_precoder = precoder(satellite_manager)

        now_2 = time.process_time()
        execution_times[monte_carlo_id] = now_2 - now
        now = now_2

    execution_times /= num_precodings_per

    end_profiling(profiler)
    print(f'{which_precoder} mean run time: {np.mean(execution_times):.5f} +- {np.std(execution_times):.5f}')


if __name__ == '__main__':
    with tf.device('CPU:0'):
        main()
