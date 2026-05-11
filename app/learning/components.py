from django_components import Component, register


@register('progress_header')
class ProgressHeader(Component):
    template_name = 'learning/components/progress_header.html'

    def get_context_data(self, current_step, total_steps):
        return {'current_step': current_step, 'total_steps': total_steps}


@register('lesson_card')
class LessonCard(Component):
    template_name = 'learning/components/lesson_card.html'

    def get_context_data(self, word, description):
        return {'word': word, 'description': description}


@register('camera_panel')
class CameraPanel(Component):
    template_name = 'learning/components/camera_panel.html'

    def get_context_data(self):
        return {}


@register('lesson_controls')
class LessonControls(Component):
    template_name = 'learning/components/lesson_controls.html'

    def get_context_data(self, prev_disabled=True):
        return {'prev_disabled': prev_disabled}

