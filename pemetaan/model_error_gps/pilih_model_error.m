%% pilih_model_error.m
% Pilih model error GPS (white noise, GM1, GM2, GM3) dari log PX4 drone diam dengan AIC dan BIC.
% Log tidak disertakan. MODE 'csv' baca csv\*_gps.csv, MODE 'ulg' baca ..\log_dipakai\*.ulg (UAV Toolbox).
% Keluaran: hasil_model_error\hasil_aic_bic.csv, grafik_autokorelasi_gm2.png

clear; clc;
DIR = fileparts(mfilename('fullpath'));
if isempty(DIR), DIR = pwd; end
MODE = 'csv';                               % 'ulg' atau 'csv'
FOLDER_ULG = fullfile(DIR, '..', 'log_dipakai');
LOGS = {'log_01', 'log_02', 'log_03', 'log_04', 'log_05'};
DT = 0.2;                                   % periode GPS 5 Hz (median selisih waktu 0,19999 s)
MAKS_SUMBU = Inf;                           % isi angka kecil (mis. 4) untuk uji cepat
OUT = fullfile(DIR, 'hasil_model_error'); if ~exist(OUT, 'dir'), mkdir(OUT); end
NAMA = {'White noise', 'GM1', 'GM2', 'GM3'}; M = numel(NAMA);
K    = [1 2 2 2];                          % jumlah parameter tiap model
R0   = 1e-10;                               % measurement noise praktis nol (model GM murni)

%% 1. ambil error posisi saat diam
X = {}; LABEL = {};
for i = 1:numel(LOGS)
    if strcmp(MODE, 'ulg')
        [G, I] = baca_ulg(fullfile(FOLDER_ULG, [LOGS{i} '.ulg']));
    else
        G = baca_csv(fullfile(DIR, 'csv', [LOGS{i} '_gps.csv']));
        I = baca_csv(fullfile(DIR, 'csv', [LOGS{i} '_imu.csv']));
    end
    seg = cari_diam(I.t_s, [I.gx0 I.gx1 I.gx2], [I.ax0 I.ax1 I.ax2], 2.0, 0.015, 0.25, 60);
    for s = 1:size(seg, 1)
        m = G.t_s >= seg(s,1) + 2 & G.t_s <= seg(s,2) - 2;
        if nnz(m) < 100 || mean(G.sat(m)) < 6 || mean(G.eph(m)) >= 5, continue; end
        la = G.lat(m); lo = G.lon(m);
        E = (lo - mean(lo)) * 111320 * cosd(mean(la));  N = (la - mean(la)) * 111320;
        X{end+1} = E(:) - mean(E); LABEL{end+1} = sprintf('%s t=%.0f E', LOGS{i}, seg(s,1)); %#ok<AGROW>
        X{end+1} = N(:) - mean(N); LABEL{end+1} = sprintf('%s t=%.0f N', LOGS{i}, seg(s,1)); %#ok<AGROW>
    end
end
nS = min(numel(X), MAKS_SUMBU); X = X(1:nS); LABEL = LABEL(1:nS);
fprintf('%d sumbu-segmen diam\n\n', nS);

%% 2. taksir parameter, AIC, BIC
AIC = zeros(nS, M); BIC = zeros(nS, M); TH = cell(nS, M); NN = zeros(nS, 1);
opt = optimset('TolX', 1e-4, 'TolFun', 1e-4, 'MaxIter', 3000, 'MaxFunEvals', 6000, 'Display', 'off');
for i = 1:nS
    x = X{i}; n = numel(x); NN(i) = n; v = var(x, 1);
    for j = 1:M
        if j == 1
            nll = nll_putih(x); th = mean(x.^2);
        else
            if j == 2, f = @(p) nll_gm1(x, exp(p(1)), exp(p(2)), r_dari(p, R0), DT); awal = [3 10 40];
            else,      f = @(p) nll_gmn(x, j-1, exp(p(1)), exp(p(2)), r_dari(p, R0), DT); awal = [0.05 0.2 0.8]; if j == 4, awal = [0.1 0.3 1]; end
            end
            nll = Inf;
            for a = awal
                p0 = [log(a) 0.5*log(v)];
                [p, fv] = fminsearch(f, p0, opt);
                if fv < nll, nll = fv; th = exp(p); end
            end
        end
        AIC(i,j) = 2*K(j) + 2*nll;  BIC(i,j) = K(j)*log(n) + 2*nll;  TH{i,j} = th;
    end
    fprintf('%2d %-32s n=%4d  dAIC = %s\n', i, LABEL{i}, n, sprintf('%8.1f', AIC(i,:) - min(AIC(i,:))));
end

%% 3. AIC dan BIC tiap model
tA = sum(AIC, 1); tB = sum(BIC, 1); [~, jA] = min(AIC, [], 2);
fprintf('\n=== Hasil pemilihan model (%d sumbu-segmen; skor terkecil = model terbaik) ===\n', nS);
fprintf('%-20s %12s %12s %16s\n', 'Model', 'Jumlah AIC', 'Jumlah BIC', 'Terbaik (segmen)');
for j = 1:M, fprintf('%-20s %12.0f %12.0f %13d/%d\n', NAMA{j}, tA(j), tB(j), sum(jA == j), nS); end
[~, jM] = min(tA); fprintf('Skor terkecil: %s\n', NAMA{jM});
P4 = cell2mat(TH(:, 3));
fprintf('Parameter GM2 (median): beta = %.3f 1/s, sigma = %.2f m\n', median(P4(:,1)), median(P4(:,2)));
fr = fopen(fullfile(OUT, 'hasil_aic_bic.csv'), 'w'); fprintf(fr, 'model,jumlah_parameter,jumlah_AIC,jumlah_BIC,terbaik_segmen\n');
for j = 1:M, fprintf(fr, '%s,%d,%.1f,%.1f,%d\n', NAMA{j}, K(j), tA(j), tB(j), sum(jA == j)); end
fclose(fr);

%% 4. cadangan: per segmen, parameter, uji inovasi
dA = AIC - min(AIC, [], 2);  dB = BIC - min(BIC, [], 2); [~, jB] = min(BIC, [], 2);
W = exp(-dA/2); W = W ./ sum(W, 2);
fp = fopen(fullfile(OUT, 'cadangan_per_segmen.csv'), 'w');
fprintf(fp, 'no,segmen,n'); for c = {'AIC', 'BIC', 'dAIC', 'dBIC', 'bobot'}, for j = 1:M, fprintf(fp, ',%s %s', c{1}, NAMA{j}); end, end
fprintf(fp, ',terbaik_AIC,terbaik_BIC\n');
for i = 1:nS
    fprintf(fp, '%d,%s,%d', i, LABEL{i}, NN(i)); fprintf(fp, ',%.2f', [AIC(i,:) BIC(i,:) dA(i,:) dB(i,:)]); fprintf(fp, ',%.4f', W(i,:));
    fprintf(fp, ',%s,%s\n', NAMA{jA(i)}, NAMA{jB(i)});
end
fclose(fp);
fq = fopen(fullfile(OUT, 'cadangan_parameter.csv'), 'w'); fprintf(fq, 'model,parameter,median,kuartil1,kuartil3\n');
PN = {{'s2 (m^2)'}, {'tau (s)', 'sigma (m)'}, {'beta (1/s)', 'sigma (m)'}, {'beta (1/s)', 'sigma (m)'}};
for j = 1:M
    P = cell2mat(TH(:, j));
    for c = 1:size(P, 2), fprintf(fq, '%s,%s,%.6g,%.6g,%.6g\n', NAMA{j}, PN{j}{c}, kuantil(P(:,c), [0.5 0.25 0.75])); end
end
fclose(fq);
LAG = [10 25]; fl = fopen(fullfile(OUT, 'cadangan_uji_inovasi.csv'), 'w');
fprintf(fl, 'model,lolos_lag10,lolos_lag25,median_p_lag10,median_p_lag25\n');
for j = 1:M
    pv = zeros(nS, 2);
    for i = 1:nS, e = inovasi(X{i}, j, TH{i,j}, R0, DT); for l = 1:2, pv(i,l) = ljung_box(e, LAG(l)); end, end
    fprintf(fl, '%s,%d,%d,%.4g,%.4g\n', NAMA{j}, sum(pv(:,1) > .05), sum(pv(:,2) > .05), median(pv(:,1)), median(pv(:,2)));
end
fclose(fl);

%% 5. autokorelasi data vs GM2
L = 150; lag = (0:L-1) * DT; AC = nan(nS, L);
for i = 1:nS
    x = X{i}; d = sum(x.^2);
    for l = 0:min(L, numel(x)) - 1, AC(i,l+1) = sum(x(1:end-l) .* x(1+l:end)) / d; end
end
b = median(P4(:,1)); rho = exp(-b*lag) .* (1 + b*lag);
f1 = figure('Visible', 'off', 'Position', [100 100 700 420]); hold on;
q = kuantil(AC, [0.25 0.75]);
fill([lag fliplr(lag)], [q(1,:) fliplr(q(2,:))], [.85 .85 .85], 'EdgeColor', 'none');
plot(lag, median(AC, 1), 'k', 'LineWidth', 2); plot(lag, rho, 'b-.', 'LineWidth', 2); grid on; xlim([0 30]);
xlabel('Selang waktu (s)'); ylabel('Autokorelasi');
legend({sprintf('Data: kuartil 1-3 (%d sumbu)', nS), 'Data: median', sprintf('Model GM2, \\beta = %.3f s^{-1}', b)});
title('Autokorelasi error GPS: data vs model GM2');
print(f1, fullfile(OUT, 'grafik_autokorelasi_gm2.png'), '-dpng', '-r300'); close(f1);
fprintf('\nHasil tersimpan di %s\n', OUT);

%% fungsi
function r = r_dari(p, R0)
    if numel(p) > 2, r = exp(p(3)); else, r = R0; end
end

function nll = nll_putih(x)
    nll = 0.5 * numel(x) * (log(2*pi*mean(x.^2)) + 1);
end

function [nll, e] = nll_gm1(x, tau, sig, r, dt)
    % GM1 diskret
    phi = exp(-dt/tau); q = sig^2 * (1 - phi^2); p = sig^2; a = 0; ll = 0; e = zeros(size(x));
    for k = 1:numel(x)
        S = p + r; y = x(k) - a; ll = ll + log(S) + y^2/S; e(k) = y / sqrt(S);
        g = p / S; a = a + g*y; p = p - g*p; a = phi*a; p = phi^2*p + q;
    end
    nll = 0.5 * (ll + numel(x) * log(2*pi));
end

function [F, Q, P0] = disk_gmn(n, b, sig, dt)
    % GM orde n, H(s) = 1/(s+b)^n
    c = poly(-b * ones(1, n)); A = [zeros(n-1, 1) eye(n-1); -fliplr(c(2:end))];
    Gm = zeros(n); Gm(n, n) = 1;
    P1 = reshape(-(kron(eye(n), A) + kron(A, eye(n))) \ Gm(:), n, n);   % persamaan Lyapunov A P + P A' + G = 0
    q = sig^2 / P1(1,1); Qc = q * Gm; P0 = q * P1; P0 = (P0 + P0') / 2;
    E = expm([-A Qc; zeros(n) A'] * dt); F = E(n+1:end, n+1:end)'; Q = F * E(1:n, n+1:end); Q = (Q + Q') / 2;
end

function [nll, e] = nll_gmn(x, n, b, sig, r, dt)
    [F, Q, P] = disk_gmn(n, b, sig, dt); s = zeros(n, 1); ll = 0; e = zeros(size(x));
    for k = 1:numel(x)
        S = P(1,1) + r; y = x(k) - s(1); ll = ll + log(S) + y^2/S; e(k) = y / sqrt(S);
        g = P(:,1) / S; s = s + g*y; P = P - g*P(1,:); s = F*s; P = F*P*F' + Q;
    end
    nll = 0.5 * (ll + numel(x) * log(2*pi));
end

function e = inovasi(x, j, th, R0, dt)
    if j == 1, e = x / sqrt(th); return; end
    if numel(th) > 2, r = th(3); else, r = R0; end
    if j == 2, [~, e] = nll_gm1(x, th(1), th(2), r, dt); else, [~, e] = nll_gmn(x, j-1, th(1), th(2), r, dt); end
end

function p = ljung_box(e, h)
    % uji Ljung-Box
    e = e(:) - mean(e); n = numel(e); d = sum(e.^2); Qs = 0;
    for k = 1:h, Qs = Qs + (sum(e(1:end-k) .* e(1+k:end)) / d)^2 / (n - k); end
    Qs = n * (n + 2) * Qs; p = 1 - gammainc(Qs/2, h/2);
end

function q = kuantil(X, p)
    % kuantil per kolom
    if isvector(X), X = X(:); end
    X = sort(X, 1); n = size(X, 1); q = zeros(numel(p), size(X, 2));
    for i = 1:numel(p)
        h = (n - 1) * p(i) + 1; lo = floor(h); hi = min(lo + 1, n); q(i,:) = X(lo,:) + (h - lo) * (X(hi,:) - X(lo,:));
    end
    if size(q, 2) == 1, q = q'; end
end

function T = baca_csv(f)
    % baca CSV jadi struct
    fid = fopen(f); kepala = strsplit(strtrim(fgetl(fid)), ','); fclose(fid);
    M = dlmread(f, ',', 1, 0);
    for i = 1:numel(kepala), T.(kepala{i}) = M(:, i); end
end

function [G, I] = baca_ulg(f)
    % baca .ulg PX4 (UAV Toolbox)
    u = ulogreader(f); t0 = seconds(u.StartTime);
    S = readTopicMsgs(u, 'TopicNames', {'sensor_combined'}, 'InstanceID', {0}); S = S.TopicMessages{1};
    I.t_s = seconds(S.timestamp) - t0; gy = double(S.gyro_rad); ac = double(S.accelerometer_m_s2);
    I.gx0 = gy(:,1); I.gx1 = gy(:,2); I.gx2 = gy(:,3); I.ax0 = ac(:,1); I.ax1 = ac(:,2); I.ax2 = ac(:,3);
    P = readTopicMsgs(u, 'TopicNames', {'vehicle_gps_position'}, 'InstanceID', {0}); P = P.TopicMessages{1};
    G.t_s = seconds(P.timestamp) - t0;
    if ismember('latitude_deg', P.Properties.VariableNames)
        G.lat = double(P.latitude_deg); G.lon = double(P.longitude_deg);
    else
        G.lat = double(P.lat) / 1e7; G.lon = double(P.lon) / 1e7;
    end
    G.sat = double(P.satellites_used); G.eph = double(P.eph);
end

function seg = cari_diam(tI, gyro, acc, win, gthr, athr, minlen)
    tepi = 0:win:tI(end); ok = false(size(tepi));
    for j = 1:numel(tepi)
        m = tI >= tepi(j) & tI < tepi(j) + win;
        if nnz(m) < 10, continue; end
        ok(j) = norm(std(gyro(m,:), 1)) < gthr && norm(std(acc(m,:), 1)) < athr;
    end
    seg = []; cur = [];
    for j = 1:numel(tepi)
        if ok(j) && isempty(cur), cur = [tepi(j) tepi(j) + win];
        elseif ok(j), cur(2) = tepi(j) + win;
        elseif ~isempty(cur), seg = [seg; cur]; cur = []; %#ok<AGROW>
        end
    end
    if ~isempty(cur), seg = [seg; cur]; end
    if ~isempty(seg), seg = seg(seg(:,2) - seg(:,1) >= minlen, :); end
end
