%main
% alg 1 non coop lin
% alg 2 non coop particles
% alg 3 coop range linearized
% alg 4 coop range particles
% alg 5 coop lidar
% alg 6 coop std belief propagation
% alg 7 ekf distributed
% alg 8 joao gaspar

%R1 = run_simulation({@alg_pred_lin, @alg_spawn_lin, @alg_pred_pf, @alg_spawn_pf}, 10, sim_config(struct('num_spawn_iter',1)));

%R2 = run_simulation({@alg_pred_lin, @alg_spawn_lin, @alg_pred_pf, @alg_spawn_pf}, 10, sim_config(struct('num_spawn_iter',3)));
%R1 = run_simulation({@alg_pred_lin, @alg_spawn_lin, @alg_pred_pf, @alg_spawn_pf}, 5, sim_config(struct('num_spawn_iter',1)));
%R1 = run_simulation({@alg_pred_lin, @alg_spawn_lin}, 10, sim_config(struct('num_spawn_iter',1)));
% R2 = run_simulation({@alg_pred_lin, @alg_spawn_lin}, 10, sim_config(struct('num_spawn_iter',2)));
% R3 = run_simulation({@alg_pred_lin, @alg_spawn_lin}, 10, sim_config(struct('num_spawn_iter',3)));
%R1 = run_simulation({@() alg_ekf_central('lidar'), @alg_ekf_central, @alg_spawn_range_lin, @alg_bp_range_lin, @alg_spawn_lidar, @alg_bp_lidar, @alg_pred_pf, @alg_spawn_range_pf}, 5, sim_config(struct('num_spawn_iter',2)));

%R = run_simulation({@alg_pred_lin}, 10, sim_config(struct('num_spawn_iter',2)));
R = run_simulation({@alg_ekf_central, @alg_pred_lin, @alg_pred_pf, @alg_spawn_range_lin, @alg_spawn_lidar, @alg_bp_range_lin, @alg_bp_lidar}, 10); %, @alg_spawn_range_pf

%R2 = run_simulation({@alg_pred_pf, @alg_spawn_range_pf}, 3, sim_config(struct('num_spawn_iter',2, 'h', 0.15)));
%R3= run_simulation({@alg_pred_pf, @alg_spawn_range_pf}, 3, sim_config(struct('num_spawn_iter',2, 'h', 0.2)));

%R4 = run_simulation({@() alg_ekf_central('lidar'), @alg_ekf_central, @alg_pred_lin, @alg_spawn_range_lin, @alg_bp_range_lin, @alg_spawn_lidar, @alg_bp_lidar}, 3, sim_config(struct('num_spawn_iter',2,'start', 1)));
%R5 = run_simulation({@alg_pred_pf, @alg_spawn_range_pf}, 3, sim_config(struct('num_spawn_iter',2, 'h', 0.15, 'start', 1)));
%R6= run_simulation({@alg_pred_pf, @alg_spawn_range_pf}, 3, sim_config(struct('num_spawn_iter',2, 'h', 0.2, 'start', 1)));
%R = run_simulation({@() alg_ekf_central('lidar'), @alg_spawn_lidar, @alg_bp_lidar}, 50);

figure('Color','w'); hold on; grid on
for a = 1:numel(R.names)
    e = R.err(:,:,:,a);  e = sort(e(~isnan(e)));
    plot(e, (1:numel(e))/numel(e), 'LineWidth',1.4);
end
set(gca,'XScale','log');
xlabel('position error [m]');  ylabel('P(error < x)');
legend(R.names, 'Location','southeast');

th = 10;
fprintf('%-16s %10s %9s %9s\n','method','P(e>10m)','median','95th');
for a = 1:numel(R.names)
    e = R.err(:,:,:,a);  e = e(~isnan(e));
    fprintf('%-16s %9.2f%% %9.3f %9.3f\n', R.names{a}, ...
            100*mean(e > th), median(e), prctile(e,95));
end

th = 2.5;  burn = 20;
for a = 1:numel(R.names)
    e = R.err(:,burn:end,:,a);  e = e(~isnan(e));
    fprintf('%-16s %9.2f%% %9.3f %9.3f\n', R.names{a}, ...
            100*mean(e>th), median(e), prctile(e,95));
end