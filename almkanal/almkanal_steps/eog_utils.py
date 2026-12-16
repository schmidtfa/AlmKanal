import mne
from attrs import define, field

from almkanal.almkanal import AlmKanalStep
from almkanal.info import AlmKanalInfo
from almkanal.defaults import default_field, step_with_defaults

from almkanal.eye_utils.eog_preproc_utils import clean_eog



@define
class EOGCleaner(AlmKanalStep):
    """Detect, correct and interpolate blinks in continuous EOG data.

    This step processes continuous EOG recordings by detecting blink events,
    optionally interpolating blink-related signal segments, and correcting
    EOG channel polarity and channel assignment.

    Blink detection is based on peaks in the EOG signal. The peak threshold
    determines the detection sensitivity, while blink_rel_height controls
    the relative height used to determine the width of detected peaks.
    Flat signal segments can be excluded from blink detection. The step
    also checks the proportion of unusable signal and can raise an error
    if this exceeds the specified maximum.

    Optionally, the EOG signal can be filtered after processing. Original
    channel names are restored after channel assignment and polarity
    correction.

    Parameters
    ----------
    eog_channels : tuple of str, length 2
        Names of the two EOG channels to process.
        Default: ('EOG001', 'EOG002').

    find_blinks : bool
        Whether to detect blink events in the EOG signal.
        Default: True.

    interpolate_blinks : bool
        Whether to interpolate the signal around detected blink events.
        Default: True.

    peak_threshold : float
        Z-score threshold used for blink peak detection. Higher values
        result in fewer detected peaks, whereas lower values increase
        detection sensitivity.
        Default: 2.0.

    blink_rel_height : float
        Relative peak height used to determine the width of detected
        blink peaks. This parameter is passed to the peak detection
        procedure to estimate the extent of each blink.
        Default: 0.8.

    blink_width_limits : tuple of float, length 2
        Minimum and maximum allowed widths of detected blink peaks in
        seconds. The values are converted to samples using the recording's
        sampling frequency.
        Default: (0.1, 0.4).

    check_and_correct_eog_polarity : bool
        Whether to check and correct the polarity of the vertical EOG
        channel.
        Default: True.

    check_and_correct_eog_channel_assignment : bool
        Whether to determine which EOG channel represents vertical and
        horizontal eye movements based on blink amplitudes, and assign
        the channels accordingly.
        Default: True.

    flat_threshold_v : float
        Voltage threshold used to identify flat or unusable signal
        segments. Segments below this threshold are excluded from
        blink detection.
        Default: 1e-8 V.

    max_bad_fraction : float
        Maximum allowed fraction of unusable samples in an EOG channel.
        Processing raises an error if the fraction of unusable samples
        exceeds this value.
        Default: 0.8.

    l_freq : float | None
        Lower cutoff frequency in Hz for optional filtering. Set to None
        to disable high-pass filtering.
        Default: 0.1 Hz.

    h_freq : float | None
        Upper cutoff frequency in Hz for optional filtering. Set to None
        to disable low-pass filtering.
        Default: 40.0 Hz.
        min_usable_samples : int
        Minimum number of usable samples required for blink detection.
        Default: 2.

    min_nr_blinks : int
        Minimum number of detected blinks required for polarity correction.
        Default: 5.

    min_assignment_events : int
        Minimum number of candidate blink events required for automatic
        EOG channel assignment.
        Default: 5.

    max_interpolation_window_s : float
        Maximum blink interval duration in seconds eligible for
        interpolation. Longer intervals remain unfilled.
        Default: 2.0.

    blink_search_radius_s : float
        Radius in seconds around candidate blink peaks used to compare
        the amplitudes of the two EOG channels during channel assignment.
        Default: 0.05.

    Notes
    -----
    File discovery, block iteration, resampling and epoching are handled
    by the surrounding pipeline. This step operates on the continuous
    Raw object passed to its run method.

    The step should be applied before resampling and epoching so that
    blink detection and interpolation operate on the continuous EOG data.
    """

    eog_channels: tuple[str, str] = default_field('eog_cleaner', 'eog_channels')

    find_blinks: bool = default_field('eog_cleaner', 'find_blinks')
    interpolate_blinks: bool = default_field('eog_cleaner', 'interpolate_blinks')

    peak_threshold: float = default_field('eog_cleaner', 'peak_threshold')
    blink_rel_height: float = default_field('eog_cleaner', 'blink_rel_height')
    blink_width_limits: tuple[float, float] = default_field('eog_cleaner', 'blink_width_limits')

    check_and_correct_eog_polarity: bool = default_field(
        'eog_cleaner', 'check_and_correct_eog_polarity'
    )
    check_and_correct_eog_channel_assignment: bool = default_field(
        'eog_cleaner', 'check_and_correct_eog_channel_assignment'
    )

    flat_threshold_v: float = default_field('eog_cleaner', 'flat_threshold_v')
    max_bad_fraction: float = default_field('eog_cleaner', 'max_bad_fraction')

    l_freq: float | None = default_field('eog_cleaner', 'l_freq')
    h_freq: float | None = default_field('eog_cleaner', 'h_freq')

    min_usable_samples: int = default_field('eog_cleaner', 'min_usable_samples')
    min_nr_blinks: int = default_field('eog_cleaner', 'min_nr_blinks')
    min_assignment_events: int = default_field('eog_cleaner', 'min_assignment_events')
    max_interpolation_window_s: float = default_field('eog_cleaner', 'max_interpolation_window_s')
    blink_search_radius_s: float = default_field('eog_cleaner', 'blink_search_radius_s')

    must_be_before: tuple = (
        'Resample',
        'EpochTRF',
        'ForwardModel',
        'SpatialFilter',
        'SourceReconstruction',
    )
    must_be_after: tuple = ()

    allow_repeated: bool = field(default=False, init=False)

    @step_with_defaults
    def run(
        self,
        data: mne.io.BaseRaw,
        info: AlmKanalInfo,
    ) -> dict:

        print('Starting EOGCleaner')

        result = clean_eog(
            data,
            eog_channels=self.eog_channels,
            find_blinks=self.find_blinks,
            interpolate_blinks=self.interpolate_blinks,
            peak_threshold=self.peak_threshold,
            blink_rel_height=self.blink_rel_height,
            blink_width_limits=self.blink_width_limits,
            check_and_correct_eog_polarity=self.check_and_correct_eog_polarity,
            check_and_correct_eog_channel_assignment=self.check_and_correct_eog_channel_assignment,
            flat_threshold_v=self.flat_threshold_v,
            max_bad_fraction=self.max_bad_fraction,
            l_freq=self.l_freq,
            h_freq=self.h_freq,
            min_usable_samples=self.min_usable_samples,
            min_nr_blinks=self.min_nr_blinks,
            min_assignment_events=self.min_assignment_events,
            max_interpolation_window_s=self.max_interpolation_window_s,
            blink_search_radius_s=self.blink_search_radius_s,
        )

        print('Finished EOGCleaner')

        return result

    def reports(
        self,
        data: mne.io.BaseRaw,
        report: mne.Report,
        info: AlmKanalInfo,
    ) -> None:
        pass
