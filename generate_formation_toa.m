% generate_formation_dense.m
% Per-drone waypointTrajectory with a SHARED TimeOfArrival, using a denser
% waypoint list that adds pins through the turns.
%
% Rigidity is exact at every waypoint, so the formation deformation scales
% with the unpinned span. Extra waypoints are placed by resampling the
% centroid trajectory every DPSI degrees of heading change: many through
% the turns, none along the straights.
%
% Run AFTER generate_central_trajectory, which must leave in the workspace:
%   pos, theta_rad, dt_sim, wpIdx, cfg
%
% Part 1 sweeps DPSI and prints the deformation for each, so one run tells
% you how dense you need to be. Part 2 builds the final set.

%% ---- formation geometry ----------------------------------------------
rings   = 1;        % 0 -> 1 drone, 1 -> 7, 2 -> 19
spacing = 15;       % m, nearest-neighbour distance

off = zeros(0,2);
for q = -rings:rings
    for r = max(-rings,-q-rings):min(rings,-q+rings)
        off(end+1,:) = spacing * [ q + r/2, r*sqrt(3)/2 ];   %#ok<SAGROW>
    end
end
off = off - mean(off,1);
N   = size(off,1);
[~, iRef] = min(vecnorm(off,2,2));          % the drone at the centroid

%% ===================== PART 1: how dense is dense enough? ============
DPSI_LIST = [180 45 30 20 15 10 6];         % 180 = original waypoints only
MINDT     = 0.4;                            % s, closest two waypoints may be

fprintf('\n--- waypoint density sweep (spacing %.1f m, range_max %.1f m) ---\n', ...
        spacing, cfg.range_max);
fprintf('  dpsi   nwp   worst edge dev   max edge d   min non-edge   topology\n');

best = NaN; bestDev = inf;
for DPSI = DPSI_LIST
    idx = pick_waypoints(theta_rad, wpIdx, dt_sim, DPSI, MINDT);
    try
        [Pt,~,~,~,~] = build_formation(pos, theta_rad, idx, off, dt_sim);
    catch ME
        fprintf('  %4g  %4d   FAILED: %s\n', DPSI, numel(idx), ME.message);
        continue
    end
    [devEdge, dEdgeMax, dNonMin, ok] = rigidity(Pt, off, spacing, cfg.range_max);
    fprintf('  %4g  %4d   %12.3f   %10.3f   %12.3f   %s\n', ...
            DPSI, numel(idx), devEdge, dEdgeMax, dNonMin, ternary(ok,'CONSTANT','CHANGES'));
    if ok && devEdge < bestDev, bestDev = devEdge; best = DPSI; end
end

if isnan(best)
    fprintf(2,'\n  no density kept the topology constant.\n');
    fprintf(2,'  try: cfg.range_max = 20, or spacing = 12, or the rigid-body\n');
    fprintf(2,'  construction with ROTATE = false (exact by definition).\n\n');
    return
end
fprintf('\n  coarsest density that works well: dpsi = %g deg\n', best);

%% ===================== PART 2: build the chosen set ==================
DPSI = best;                        % <- override by hand if you prefer
idx  = pick_waypoints(theta_rad, wpIdx, dt_sim, DPSI, MINDT);
[P, V, Ag, TH, ts] = build_formation(pos, theta_rad, idx, off, dt_sim);
Ms = size(P,1);

% body-frame acceleration: the filter input, one per drone
Ab = zeros(Ms,2,N);
for n = 1:N
    c = cos(TH(:,n));  s = sin(TH(:,n));
    Ab(:,:,n) = [  c.*Ag(:,1,n) + s.*Ag(:,2,n), ...
                  -s.*Ag(:,1,n) + c.*Ag(:,2,n) ];
end

[devEdge, dEdgeMax, dNonMin, ok] = rigidity(P, off, spacing, cfg.range_max);
fprintf('\n--- final set: %d drones, %d waypoints, dpsi = %g, T = %.1f s ---\n', ...
        N, numel(idx), DPSI, ts(end));
fprintf('  worst edge deviation   : %.3f m\n', devEdge);
fprintf('  max edge distance      : %.3f m   (range_max %.1f)\n', dEdgeMax, cfg.range_max);
fprintf('  min non-edge distance  : %.3f m\n', dNonMin);
fprintf('  topology               : %s\n', ternary(ok,'CONSTANT','CHANGES'));
fprintf('  reference drone        : %d  (|o| = %.1f m)\n', iRef, norm(off(iRef,:)));

%% ---- per-drone propagation residual ---------------------------------
Ad  = [eye(2), dt_sim*eye(2); zeros(2), eye(2)];
Bd  = [dt_sim^2/2*eye(2); dt_sim*eye(2)];
ref = cfg.sigma_a * dt_sim;
fprintf('\n  drone   |o|     res_v 95th    res_v max   (/ref)   res_p max\n');
for n = 1:N
    r = zeros(4, Ms-1);
    for i = 1:Ms-1
        th = atan2( mean(sin(TH(i:i+1,n))), mean(cos(TH(i:i+1,n))) );
        ab = (Ab(i,:,n) + Ab(i+1,:,n)).' / 2;
        ag = [cos(th), -sin(th); sin(th), cos(th)] * ab;
        r(:,i) = [P(i+1,:,n).'; V(i+1,:,n).'] ...
               - (Ad*[P(i,:,n).'; V(i,:,n).'] + Bd*ag);
    end
    rvn = vecnorm(r(3:4,:));  rpn = vecnorm(r(1:2,:));
    fprintf('  %4d  %5.1f    %9.3e    %9.3e   %6.1f   %9.3e\n', ...
            n, norm(off(n,:)), prctile(rvn,95), max(rvn), max(rvn)/ref, max(rpn));
end
fprintf('  (ref = sigma_a*dt = %.3e m/s)\n\n', ref);

%% ---- plots ----------------------------------------------------------
wpC = pos(idx,1:2);
figure('Color','w','Position',[80 80 1080 480]);

subplot(1,2,1); hold on; grid on; axis equal
plot(pos(:,1), pos(:,2), '-', 'Color',[.88 .88 .88], 'LineWidth',3, ...
     'DisplayName','centroid path');
cmap = lines(N);
for n = 1:N
    plot(P(:,1,n), P(:,2,n), '-', 'Color',cmap(n,:), 'LineWidth',0.9, ...
         'HandleVisibility','off');
end
plot(wpC(:,1), wpC(:,2), 'ks', 'MarkerSize',4, 'MarkerFaceColor','w', ...
     'DisplayName','waypoints');
for j = round(linspace(1, Ms, 13))
    plot(squeeze(P(j,1,:)), squeeze(P(j,2,:)), 'k.', 'MarkerSize',7, ...
         'HandleVisibility','off');
end
xlabel('x [m]'); ylabel('y [m]');
title(sprintf('tracks, %d waypoints', numel(idx)));
legend('Location','best');

subplot(1,2,2); hold on; grid on
nom = zeros(0,1); D = zeros(Ms,0);
for a = 1:N
    for b = a+1:N
        nom(end+1,1) = norm(off(a,:)-off(b,:));            %#ok<SAGROW>
        D(:,end+1)   = vecnorm(P(:,:,a)-P(:,:,b), 2, 2);   %#ok<SAGROW>
    end
end
plot(ts, D(:, abs(nom-spacing)<1e-6), 'LineWidth',0.9);
yline(spacing, 'k--', 'nominal');
yline(cfg.range_max, 'r--', 'range\_max');
xline(ts(1) + (idx-1)*dt_sim, ':', 'Color',[.8 .8 .8], 'HandleVisibility','off');
xlabel('t [s]'); ylabel('distance [m]');
title('edge-pair distances (dotted = waypoints)');

%% ===================== local functions ===============================
function idx = pick_waypoints(theta_rad, wpIdx, dt_sim, DPSI, MINDT)
% Original waypoints, plus one every DPSI degrees of heading change.
    M     = numel(theta_rad);
    thu   = unwrap(theta_rad);
    force = false(M,1);  force([1; wpIdx(:); M]) = true;
    keep  = force;
    last  = 1;
    for i = 2:M
        if keep(i)
            last = i;
        elseif abs(thu(i) - thu(last)) >= deg2rad(DPSI)
            keep(i) = true;  last = i;
        end
    end
    idx = find(keep);
    % drop non-forced waypoints that crowd the previous one
    j = 1;
    while j < numel(idx)
        if (idx(j+1)-idx(j))*dt_sim < MINDT && ~force(idx(j+1))
            idx(j+1) = [];
        else
            j = j + 1;
        end
    end
end

function [P, V, Ag, TH, ts] = build_formation(pos, theta_rad, idx, off, dt_sim)
% One waypointTrajectory per drone through offset copies of the waypoints,
% all sharing the centroid's arrival times and courses.
    N    = size(off,1);
    wpC  = pos(idx,1:2);
    thC  = theta_rad(idx);
    toaC = (idx-1) * dt_sim;
    hdgC = rad2deg(thC + pi/2);                % Course = theta + 90 deg

    Pc = cell(N,1); Vc = cell(N,1); Ac = cell(N,1); Tc = cell(N,1);
    for n = 1:N
        o   = off(n,:);
        wpn = [ wpC(:,1) + cos(thC)*o(1) - sin(thC)*o(2), ...
                wpC(:,2) + sin(thC)*o(1) + cos(thC)*o(2), ...
                zeros(numel(idx),1) ];
        tn = waypointTrajectory(wpn, TimeOfArrival = toaC, ...
                                     Course        = hdgC, ...
                                     SampleRate    = 1/dt_sim);
        p = []; v = []; a = []; th = [];  k = 1;
        while ~isDone(tn)
            [p(k,:), qk, v(k,:), a(k,:), ~] = tn();     %#ok<AGROW>
            e = quat2eul(qk);  th(k,1) = e(1) - pi/2;   %#ok<AGROW>
            k = k + 1;
        end
        Pc{n} = p(:,1:2); Vc{n} = v(:,1:2); Ac{n} = a(:,1:2); Tc{n} = th;
    end
    Ms = min(cellfun(@(x) size(x,1), Pc));      % trim to the shortest
    P = zeros(Ms,2,N); V = zeros(Ms,2,N); Ag = zeros(Ms,2,N); TH = zeros(Ms,N);
    for n = 1:N
        P(:,:,n) = Pc{n}(1:Ms,:); V(:,:,n) = Vc{n}(1:Ms,:);
        Ag(:,:,n) = Ac{n}(1:Ms,:); TH(:,n) = Tc{n}(1:Ms);
    end
    ts = (0:Ms-1).' * dt_sim;
end

function [devEdge, dEdgeMax, dNonMin, ok] = rigidity(P, off, spacing, rmax)
    N = size(off,1);
    nom = zeros(0,1); dmax = zeros(0,1); dmin = zeros(0,1); dev = zeros(0,1);
    for a = 1:N
        for b = a+1:N
            d = vecnorm(P(:,:,a) - P(:,:,b), 2, 2);
            nm = norm(off(a,:) - off(b,:));
            nom(end+1,1)  = nm;                      %#ok<AGROW>
            dev(end+1,1)  = max(abs(d - nm));        %#ok<AGROW>
            dmax(end+1,1) = max(d);                  %#ok<AGROW>
            dmin(end+1,1) = min(d);                  %#ok<AGROW>
        end
    end
    isE     = abs(nom - spacing) < 1e-6;
    devEdge = max(dev(isE));
    dEdgeMax = max(dmax(isE));
    isN     = nom > rmax;
    dNonMin = min(dmin(isN));
    ok      = dEdgeMax < rmax && dNonMin > rmax;
end

function s = ternary(c, a, b)
    if c, s = a; else, s = b; end
end