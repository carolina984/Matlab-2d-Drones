% sweep.m   -- run the whole grid and save it
clear

sig_th = [0.035 0.100];        % good / bad heading sd [rad]
rings = [1 2];               % -> 7 and 19 drones (check the printout!)
nuav   = [7 19];
iter   = [2 4];                % num_spawn_iter = graph diameter
ct     = [0.5 1 2 5 10];    % s between cooperation rounds
gps    = [0.01 0.05 0.10 0.15 0.20 0.30];
nmc    = 10;                   % worlds per cell

algs = {@alg_ekf_central, @alg_pred_lin, @alg_spawn_range_lin, @alg_bp_range_lin, ...
        @alg_spawn_lidar, @alg_bp_lidar};

err  = nan(2, 2, numel(ct), numel(gps), numel(algs));
nees = nan(2, 2, numel(ct), numel(gps), numel(algs));

for t = 2:2
  for f = 2:2
    for c = 1:numel(ct)
      for g = 1:numel(gps)

        cfg = sim_config();
        cfg.sigma_theta      = sig_th(t);
        cfg.traj.rings       = rings(f);
        cfg.num_uavs         = nuav(f);
        cfg.gps_receivers    = 1:nuav(f);
        cfg.num_spawn_iter   = iter(f);
        cfg.correction_t     = ct(c);
        cfg.gps_availability = gps(g);

        R = run_simulation(algs, nmc, cfg);

        err(t,f,c,g,:) = mean(R.runMean, 1);
        if isfield(R,'runNees')
            nees(t,f,c,g,:) = mean(R.runNees, 1);
        end
        names = R.names;

        fprintf('>>> th=%.3f  n=%d  ct=%4.1f  gps=%.2f   DONE\n', ...
                sig_th(t), nuav(f), ct(c), gps(g));
        close all
        save('sweep_2_2.mat','err','nees','names','sig_th','nuav','ct','gps');
      end
    end
  end
end

disp('finished')