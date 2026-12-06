% plot_sweep.m  -- 4 panels: gps availability (x) vs cooperation interval (y)
%                  colour = method error / EKF error
%                  blue = cooperation helps, red = cooperation hurts
clear
load('sweep.mat')

method = 'BP-Range_lin';     % run again with 'BP-LiDAR' to see the contrast
iM = find(strcmp(names, method));
iE = find(strcmp(names, 'EKF'));

lab = {'good \theta, 7 drones',  'good \theta, 19 drones', ...
       'bad \theta, 7 drones',   'bad \theta, 19 drones'};

% blue -> white -> red, white exactly at 1
n = 64;
cmap = [ linspace(0.1,1,n)' linspace(0.35,1,n)' linspace(0.65,1,n)' ;
         linspace(1,0.75,n)' linspace(1,0.12,n)' linspace(1,0.12,n)' ];

figure('Color','w','Position',[80 80 1000 820])
p = 0;
for t = 1:2
  for f = 1:2
    p = p + 1;
    subplot(2,2,p)

    Z = squeeze(err(t,f,:,:,iM) ./ err(t,f,:,:,iE));   % nct x ngps

    imagesc(Z)
    colormap(cmap)
    clim([0 2])                % 1 is the middle = white  (use caxis if older MATLAB)
    colorbar

    % write the number in every cell
    for c = 1:numel(ct)
      for g = 1:numel(gps)
        text(g, c, sprintf('%.2f', Z(c,g)), ...
             'HorizontalAlignment','center', 'FontSize',9)
      end
    end

    set(gca, 'XTick',1:numel(gps), 'XTickLabel', gps, ...
             'YTick',1:numel(ct),  'YTickLabel', ct)
    xlabel('GPS availability')
    ylabel('cooperation interval [s]')
    title(lab{p})
  end
end
sgtitle(sprintf('%s / EKF    (<1 helps, >1 hurts)', method))

% and as text, for the thesis
for t = 1:2
  for f = 1:2
    fprintf('\n%s  (%s / EKF)\n', lab{(t-1)*2+f}, method);
    fprintf('  ct \\ gps'); fprintf('%8.2f', gps); fprintf('\n');
    Z = squeeze(err(t,f,:,:,iM) ./ err(t,f,:,:,iE));
    for c = 1:numel(ct)
      fprintf('%10.1f', ct(c)); fprintf('%8.2f', Z(c,:)); fprintf('\n');
    end
  end
end