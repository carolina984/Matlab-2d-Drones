function alg = alg_ekf_central(mode)
%ALG_EKF_CENTRAL  One EKF over the stacked state of every drone.
%
%   alg_ekf_central()          ranges  -- pair with SPAWN-lin / BP-Range
%   alg_ekf_central('lidar')   LiDAR   -- pair with SPAWN-LiDAR / BP-LiDAR
%
%   In your harness:
%       run_simulation({@alg_pred_lin, @alg_spawn_range_lin, ...
%                       @alg_bp_range_lin, @alg_ekf_central}, 50)
%       run_simulation({..., @() alg_ekf_central('lidar')}, 50)
%
%   THE POINT
%   One filter sees every measurement and keeps the full 4n x 4n covariance,
%   cross terms included. In a linear-Gaussian world nothing distributed can
%   beat it, so the gap to SPAWN is the cost of distribution as a number --
%   and any distributed method that DOES beat it is a bug, which makes this
%   a free correctness check on the whole harness.
%
%   WHY C HAS NO NEIGHBOUR TERM
%   intermeasurement_range_linearized uses cov = A*Pj*A' + R, and
%   intermeasurements_lidar uses C = R_*Hj*Pj*Hj'*Rt_ + ..., because there
%   drone j's position is an outside quantity known with error. Here it is
%   part of the state, so that uncertainty already lives in the joint P.
%   Adding it again would inflate the innovation covariance, make this
%   filter worse than it should be, and let a distributed method beat the
%   optimum -- which would look like a bug somewhere else entirely.
%
%   FAIRNESS
%   Same measurements at the same times as SPAWN: velocity and GPS every
%   step, inter-drone measurements every cfg.correction_t seconds, both
%   directions of every link, cfg.num_spawn_iter passes.
%
%   The iterations do NOT mean the same thing. SPAWN iterates to push
%   information around the graph; this filter already has everything and
%   iterates only to re-linearise, so each pass restarts from the prior --
%   a proper iterated EKF -- rather than folding the same measurement in
%   num_spawn_iter times. Say so in the text or a reader will assume it was
%   given an unfair advantage.
%
%   A joint filter does not fit the per-drone interface, so it sets
%   alg.joint and run_simulation needs the six-line patch (see below).

if nargin < 1 || isempty(mode), mode = 'range'; end

alg.name        = ['EKF-central-' mode];
alg.mode        = mode;
alg.joint       = true;
alg.init        = @init;
alg.predict_all = @(S, meas, k, cfg) predict_all(S, meas, k, cfg);
alg.correct     = @(S, meas, k, cfg) correct(S, meas, k, cfg, mode);
alg.estimate    = @estimate;
end

% -------------------------------------------------------------------------
function s = init(cfg, x0)
s.mu = x0;                    % per drone; the joint is built on step 2
s.P  = cfg.P_0;
end

% -------------------------------------------------------------------------
function S = predict_all(S, meas, k, cfg)
n = numel(S);
b = @(i) 4*(i-1) + (1:4);

% ---- build the joint once ----------------------------------------------
% generate_measurements draws each drone's initial error independently, so
% at t = 0 the joint covariance genuinely IS block diagonal. From the first
% shared measurement on it is not, and those off-diagonal blocks are exactly
% what a distributed filter cannot keep.
if ~isfield(S{1}, 'J')
    J.mu = zeros(4*n, 1);
    J.P  = zeros(4*n);
    for i = 1:n
        J.mu(b(i))      = S{i}.mu;
        J.P(b(i), b(i)) = S{i}.P;
    end
else
    J = S{1}.J;
end

H_vel = cfg.H_vel;
H_gps = [1 0 0 0; 0 1 0 0];

% ---- prediction, block by block (process noise is independent per drone)
F  = zeros(4*n);
Q  = zeros(4*n);
mu = J.mu;
for i = 1:n
    th  = meas.theta(i,k);
    u   = meas.u(:,i,k);
    Rt_ = [cos(th) sin(th); -sin(th) cos(th)];       % body -> global
    dRt_= [-sin(th) cos(th); -cos(th) -sin(th)];
    dR_ = [0 -1; 1 0] * [cos(th) -sin(th); sin(th) cos(th)];

    mu(b(i))     = cfg.A*J.mu(b(i)) + cfg.B*(Rt_*u);
    F(b(i),b(i)) = cfg.A;
    Q(b(i),b(i)) = (cfg.B*dRt_*u)*cfg.sigma_theta^2*(u.'*dR_*cfg.B.') + cfg.B * cfg.A_noise * cfg.B.'; %cfg.Q_cov;
end
P = (F*J.P*F.') + Q;

% ---- local measurements, in information form (exactly as the per-drone
%      filter does them, just placed into the right block)
Lam = inv(P);
eta = Lam*mu;
for i = 1:n
    th  = meas.theta(i,k);
    R_  = [cos(th) -sin(th); sin(th) cos(th)];       % global -> body
    Rt_ = R_.';
    dR_ = [0 -1; 1 0] * R_;
    dRt_= [-sin(th) cos(th); -cos(th) -sin(th)];

    % velocity: heading error inflates the measurement noise
    v  = mu(b(i));
    C  = (dR_*H_vel*v*cfg.sigma_theta^2*v.'*H_vel.'*dRt_) + R_*cfg.V_cov*Rt_;
    Hv = zeros(2, 4*n);  Hv(:, b(i)) = R_*H_vel;
    Lam = Lam + Hv.'*(C\Hv);
    eta = eta + Hv.'*(C\meas.vel(:,i,k));

    if meas.gps_on(k, i)
        Hg = zeros(2, 4*n);  Hg(:, b(i)) = H_gps;
        Lam = Lam + Hg.'*(cfg.gps_cov\Hg);
        eta = eta + Hg.'*(cfg.gps_cov\meas.gps(:,i,k));
    end
end

J.P  = inv(Lam);
J.mu = J.P*eta;
for i = 1:n, S{i}.J = J;  S{i}.idx = i; end
end

% -------------------------------------------------------------------------
function S = correct(S, meas, k, cfg, mode)
n   = numel(S);
b   = @(i) 4*(i-1) + (1:4);
J   = S{1}.J;
Lam0 = inv(J.P);                 % the prior enters ONCE per pass
eta0 = Lam0*J.mu;
mu   = J.mu;
P    = J.P;

useL = strcmpi(mode, 'lidar');
if useL, z = meas.z_lidar(:,:,:,k); else, z = meas.z_range(:,:,k); end

for it = 1:cfg.num_spawn_iter
    lin = mu;                    % linearise here ...
    Lam = Lam0;  eta = eta0;     % ... but restart from the prior
    for i = 1:n
        for j = 1:n
            if j == i, continue; end

            if useL
                if isnan(z(1,i,j)), continue; end
                th  = meas.theta(i,k);
                R_  = [cos(th) -sin(th); sin(th) cos(th)];
                dR_ = [0 -1; 1 0] * R_;
                d   = lin(4*(j-1)+(1:2)) - lin(4*(i-1)+(1:2));
                aux = dR_*d;
                % NO Pj term: j's uncertainty is already in the joint P
                C   = aux*cfg.sigma_theta^2*aux.' + cfg.lidar_std^2*eye(2);
                H   = zeros(2, 4*n);
                H(:, 4*(i-1)+(1:2)) = -R_;
                H(:, 4*(j-1)+(1:2)) =  R_;
                resid = z(:,i,j) - R_*d;                 % z - h(lin)
                Lam = Lam + H.'*(C\H);
                eta = eta + H.'*(C\(resid + H*lin));
            else
                if isnan(z(i,j)), continue; end
                d = lin(4*(j-1)+(1:2)) - lin(4*(i-1)+(1:2));
                r = norm(d);
                if r < 1e-9, continue; end
                u = (d/r).';                             % 1 x 2, i -> j
                H = zeros(1, 4*n);
                H(4*(i-1)+(1:2)) = -u;
                H(4*(j-1)+(1:2)) =  u;
                resid = z(i,j) - r;                      % z - h(lin)
                C = cfg.range_std^2;                     % NO Pj term
                Lam = Lam + H.'*H/C;
                eta = eta + H.'*(resid + H*lin)/C;
            end
        end
    end
    P  = inv(Lam);
    mu = P*eta;
end

J.mu = mu;  J.P = P;
for i = 1:n, S{i}.J = J;  S{i}.idx = i; end
end

% -------------------------------------------------------------------------
function mu = estimate(s)
if isfield(s, 'J')
    mu = s.J.mu(4*(s.idx-1) + (1:4));
else
    mu = s.mu;                   % before the first predict
end
end
