clear
cfg = sim_config();

high_speed = 7;%speed exiting curves
low_speed = 7; %speed entering curves

rect = [0 0; 500 0; 500 700; 0 700];

cs = uavCoverageSpace(Polygons={rect}, ...
    UnitWidth = 150, ...
    UnitLength = 50, ...
    ReferenceHeight = 0, ...
    Sidelap = 0, ...
    UseLocalCoordinates=true);

setCoveragePattern(cs, 1, SweepAngle=0);

cp = uavCoveragePlanner(cs, Solver="Exhaustive");

[wps, soln] = plan(cp, [0 0 0], [600 0 0]);

% remove takeoff and landing waypoints
wp = wps(2:end-1, :);

% calculate heading at each waypoint
heading = zeros(size(wp,1),1);
for k = 1:2:size(wp,1)
    d = wp(k+1,1:2) - wp(k,1:2);
    heading(k) = atan2d(d(2), d(1));
    heading(k+1) = heading(k);
end

% calculate groundspeed at each waypoint
A = [high_speed; low_speed];
n = size(wp,1) / 2;
speed = repmat(A,n,1);
speed(1) = 0;
speed(end) = 7;

dt_sim = 0.1 ;
traj = waypointTrajectory(wp, GroundSpeed = speed, Course = heading, SampleRate  = 1/dt_sim);

k = 1;
while ~isDone(traj)
    [pos(k,:), quart_aux, vel(k,:), acc(k,:), ~] = traj();
    rot_vec(k, :) =  quat2eul(quart_aux);
    k = k + 1;
end

%% extract heading information in rad
theta_rad    = rot_vec(:, 1) - pi/2;
theta_deg   = rad2deg(theta_rad);   

%Positive Rotation (CW)
acc_b = [cos(theta_rad).*acc(:,1) + sin(theta_rad).*acc(:,2), -sin(theta_rad).*acc(:,1) + cos(theta_rad).*acc(:,2), acc(:,3)];
acc_b = acc_b(:, 1:2);

vel_b = [cos(theta_rad).*vel(:,1) + sin(theta_rad).*vel(:,2), -sin(theta_rad).*vel(:,1) + cos(theta_rad).*vel(:,2), vel(:,3)];
vel_b = vel_b(:, 1:2);

%% Verification
pos_guess = pos(1,1:2);
vel_guess = vel(1,1:2);
acc_guess = acc(1,1:2);

theta_meas = theta_rad(1);
acc_guess(1, :) = [cos(theta_meas).*acc_b(1,1) - sin(theta_meas).*acc_b(1,2), +sin(theta_meas).*acc_b(1,1) + cos(theta_meas).*acc_b(1,2)];

for i = 2:1:size(pos,1)
    theta_meas = theta_rad(i);
    acc_guess(i, :) = [cos(theta_meas).*acc_b(i,1) - sin(theta_meas).*acc_b(i,2), +sin(theta_meas).*acc_b(i,1) + cos(theta_meas).*acc_b(i,2)];

    vel_guess(i, :) = vel_guess(i-1, :) + acc_guess(i-1, :) * dt_sim;
    pos_guess(i, :) = pos_guess(i-1, :) + vel_guess(i-1, :) * dt_sim + 0.5*acc_guess(i-1, :)*dt_sim*dt_sim; 
    
    current_guess = [pos_guess(i, :), vel_guess(i,:)].';

    %one step residual
    res(:,i) = [pos(i,1:2), vel(i,1:2)].' - (cfg.A * [pos(i-1,1:2), vel(i-1,1:2)].'+ cfg.B * acc_guess(i-1, 1:2).');

end


rp = vecnorm(res(1:2,:));            % per-step position residual
rv = vecnorm(res(3:4,:));            % per-step velocity residual
cp = vecnorm(pos_guess(:,1:2) - pos(:,1:2), 2, 2);  % cumulative position error
ref = cfg.sigma_a * cfg.dt;          % process noise per step, for scale

M = size(pos,1)

fprintf('\n--- propagation residual (dt = %.2f s, %d steps) ---\n', cfg.dt, M-1);
fprintf('  velocity  median %.3e   95th %.3e   max %.3e  m/s\n', ...
        median(rv), prctile(rv,95), max(rv));
fprintf('  position  median %.3e   95th %.3e   max %.3e  m\n', ...
        median(rp), prctile(rp,95), max(rp));
fprintf('  process noise sigma_a*dt = %.3e m/s per step\n', ref);
fprintf('  steps with res_v > sigma_a*dt : %d of %d (%.1f%%)\n', ...
        nnz(rv > ref), numel(rv), 100*mean(rv > ref));
fprintf('  cumulative dead-reckoning error: max %.2f m\n\n', max(cp));
%% ---- guessed vs true trajectory ---------------------------------------
tt = (0:size(pos,1)-1).' * dt_sim;

% sample index nearest each waypoint, to mark the corners
wpIdx = zeros(size(wp,1),1);
for j = 1:size(wp,1)
    [~, wpIdx(j)] = min(vecnorm(pos(:,1:2) - wp(j,1:2), 2, 2));
end

figure('Color','w','Position',[80 80 1150 470]);

subplot(1,2,1); hold on; grid on; axis equal
plot(wp(:,1), wp(:,2), 's', 'MarkerSize',7, 'Color',[.5 .5 .5], ...
     'MarkerFaceColor',[.88 .88 .88], 'DisplayName','waypoints');
plot(pos(:,1), pos(:,2), '-', 'Color',[.25 .25 .25], 'LineWidth',2.6, ...
     'DisplayName','true');
plot(pos_guess(:,1), pos_guess(:,2), '-', 'Color',[.85 .15 .15], 'LineWidth',1.2, ...
     'DisplayName','dead reckoned');
plot(pos(1,1),   pos(1,2),   'o', 'Color',[0 .6 .2], 'MarkerSize',9, 'LineWidth',1.8, ...
     'DisplayName','start');
plot(pos(end,1), pos(end,2), 'o', 'Color',[0 .3 .9], 'MarkerSize',9, 'LineWidth',1.8, ...
     'DisplayName','true end');
plot(pos_guess(end,1), pos_guess(end,2), 'x', 'Color',[.85 .15 .15], ...
     'MarkerSize',12, 'LineWidth',2, 'DisplayName','DR end');
xlabel('x [m]'); ylabel('y [m]');
title(sprintf('\\Deltat = %.2f s,  final DR error %.2f m', dt_sim, cp(end)));
legend('Location','eastoutside');

subplot(1,2,2); hold on; grid on
e = pos_guess(:,1:2) - pos(:,1:2);
xline(tt(wpIdx), ':', 'Color',[.7 .7 .7], 'HandleVisibility','off');
plot(tt, e(:,1), 'LineWidth',1.1, 'DisplayName','x error');
plot(tt, e(:,2), 'LineWidth',1.1, 'DisplayName','y error');
plot(tt, cp,     'k-', 'LineWidth',1.7, 'DisplayName','|error|');
xlabel('t [s]'); ylabel('error [m]');
title('dead-reckoning error (dotted = waypoints)');
legend('Location','northwest');

%% ---- figure

tr = (0:M-1).' * dt_sim;
figure('Color','w','Position',[80 80 1000 640]);

subplot(2,2,1); hold on; grid on
plot(tr, rv, 'LineWidth',0.9);
yline(ref,'r--','\sigma_a \Delta t');
set(gca,'YScale','log');
xlabel('t [s]'); ylabel('|res_v| [m/s]'); title('per-step velocity residual');

subplot(2,2,2); hold on; grid on
plot(tr, rp, 'LineWidth',0.9);
set(gca,'YScale','log');
xlabel('t [s]'); ylabel('|res_p| [m]'); title('per-step position residual');

subplot(2,2,3); grid on
plot((0:M-1).'*dt_sim, cp, 'LineWidth',1.2);
xlabel('t [s]'); ylabel('error [m]'); title('cumulative dead reckoning');

subplot(2,2,4); hold on; grid on
histogram(log10(rv(rv>0)), 40);
xline(log10(ref),'r--');
xlabel('log_{10} |res_v| [m/s]'); ylabel('count'); title('residual distribution');