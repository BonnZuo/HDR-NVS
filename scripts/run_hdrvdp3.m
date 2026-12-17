% HDR-VDP-3 3.0.7 quality, single fixed display mapping for all views.
warning('off', 'Octave:shadowed-function');
pkg('local_list', getenv('HDRVDP_PACKAGE_LIST'));
pkg load image;
pkg load statistics;
addpath(getenv('HDRVDP_TOOLBOX'));
load(getenv('HDRVDP_INPUT'));
count = size(predictions, 1);
quality_jod = zeros(count, 1);
quality_q = zeros(count, 1);
for i = 1:count
  pred = squeeze(predictions(i,:,:,:));
  ref = squeeze(references(i,:,:,:));
  result = hdrvdp3('quality', pred, ref, 'rgb-native', ppd, {'use_gpu', false});
  quality_jod(i) = result.Q_JOD;
  quality_q(i) = result.Q;
  fprintf('HDRVDP view %d/%d: Q_JOD=%f\n', i, count, quality_jod(i));
end
save('-mat7-binary', getenv('HDRVDP_OUTPUT'), 'quality_jod', 'quality_q');
