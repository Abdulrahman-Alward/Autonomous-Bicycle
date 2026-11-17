/* PPO v2 - Synthetic Simulation-Trained Reaction-Wheel Controller.
 * SOFTWARE INTEGRATION ONLY - NOT HARDWARE VALIDATED.
 *
 * C example: checks the exported policy against the test vectors in policy_weights.h and shows one call.
 * No hardware code: nothing here drives a motor.
 *
 *   cc -O2 -std=c99 -Imodel -o ppo_v2_check examples/ppo_v2_c_example.c -lm && ./ppo_v2_check   (from the package folder)
 */
#include <math.h>
#include <stdio.h>
#include "ppo_v2_policy_weights.h"

int main(void) {
    float act[RWRL_ACT_DIM];
    double worst = 0.0;
    int k, j;
    for (k = 0; k < RWRL_N_TEST; k++) {
        rwrl_policy(&rwrl_test_obs[k * RWRL_OBS_DIM], act);
        for (j = 0; j < RWRL_ACT_DIM; j++) {
            double d = fabs((double)act[j] - (double)rwrl_test_act[k * RWRL_ACT_DIM + j]);
            if (d > worst) worst = d;
        }
    }
    printf("test vectors: %d, max |difference| = %.3g -> %s\n", RWRL_N_TEST, worst, worst <= 1e-6 ? "PASS" : "FAIL");

    /* one example call: lean +1 deg, still, wheel stopped, zero history (normalised as in training) */
    {
        const float theta = 0.017453292f, theta_dot = 0.0f, omega = 0.0f;
        float obs[RWRL_OBS_DIM] = {theta / 0.2617993877991494f, theta_dot / 5.0f, omega / 419.5804195804196f,
                                   0.0f, 0.0f, 0.0f};
        rwrl_policy(obs, act);
        printf("example: +1 deg lean -> raw command %.4f (motor output disabled in this example)\n", act[0]);
    }
    return worst <= 1e-6 ? 0 : 1;
}
